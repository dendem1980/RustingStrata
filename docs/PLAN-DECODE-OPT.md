# План оптимизации decode (gemma4 resident) — для новой сессии

Составлен 2027-01-01 по итогам профиля verify (см. `PLAN-GPU-RESIDENT.md`, записи за 2027-01-01).
Ветка: `gemma4-gpu-mtp` (запушена в `dendem1980/RustingStrata`). Prod на ai1 — Qwen4, не трогать без окна.

## Текущие числа (бенч-эталон: gemma-4-26B, prompt 12825, 256 gen, resident, chunk 4096, par=1)

| конфигурация | результат |
|---|---|
| baseline, без MTP | 46.0 tok/s (шаг 21.7 ms) |
| MTP k=1 (GPU-драфтер) | 43.5 tok/s (verify ~36–39 ms × 1.7 токена) — паритет |
| par=2 без MTP | 48.15 s wall (agg 17.8 tok/s) — лучшая plain-конфигурация |
| prefill | ~660 tok/s (агрегат), stream par=2 ~330 |

Профиль verify-прохода (t=2), GPU ~31 ms + хост ~5 ms:
**decode attention 10.8 ms (35%)** · плотная gemv-цепочка 8.1 ms (26%) · moe_gemv 6.1 ms (20%) ·
rms+rope+quant_xq ~5.2 ms (17%). Baseline-шаг t=1: ~19 ms GPU + 2.7 ms хост.

Решения, принятые 2027-01-01 (не пересматривать без данных):
- MTP k=1 оставлен на паритете; **k=2 не помогать не будет** (attention/moe ~линейны по строкам,
  токены — нет: 1.7 → ~2.1). Возврат к k имеет смысл только после ускорения attention.
- Option A (host-драфтер) — тупик (131 ms/draft). Option C (двойной GpuG4) — не нужен (драфтинг 466 ms из 15 s).
- Плотные проекции при t ≤ TMAX идут через GEMV (хелпер `dense` в `gpu_prefill.rs`) — сделано.

## Workstream 1 (малый, начать отсюда): батчить per-row диспатчи

В `step_rows` (и `prefill_chunk`) на каждый ряд: rope_pairs (q и k), kv_store, attn_decode_gq —
3–4 диспатча × 30 слоёв × ряды. Хостовый зазор verify ~5 ms/проход — в основном здесь
(+ readback логоитов 2×262144 и accept/rollback).

Что проверить (ядра уже есть, вопрос семантики многострочности):
- `kv_store(..., n_rows, store, hd)` — сейчас вызывается с 1; два ряда одного слота — соседние
  позиции, запись вдвоём должна быть тривиальна.
- `rope_pairs` — принимает слово позиции на ряд; проверить, можно ли два ряда с разными позициями
  одним диспатчем (или батчить q+k одного ряда).
- `attn_decode_gq(..., rows, ...)` — параметр рядов уже есть (сейчас 1); проверить per-row store/pos.

Ожидание: −2..3 ms/verify-проход → MTP ~46–48 tok/s (паритет → небольшой выигрыш), baseline почти
не меняется (t=1 уже один ряд). Риск низкий.

## Workstream 2 (средний): общий скан attention для соседних рядов

~146–156 µs на (ряд, слой) — скан кэша на каждый ряд отдельно; два соседних ряда одного слота
сканируют почти одинаковый K/V. Идея: один вызов на Rquery-ряд против общего префикса кэша —
загрузка ключей общая, softmax по рядам.

Сначала замерить: сколько из 146 µs — диспатч-оверхед, сколько скан (сравнить `attn_decode g256`
на коротком промпте vs 12825 — данные есть в дампах `STRATA_VK_PROF`). Если оверхед доминирует —
дешевле батчить диспатчи (WS1), ядро не нужно.

Ожидание при удаче: decode attention −30..50% → шаг ~19–20 ms, verify ~28–30 ms; выигрывают и MTP
(~52–55 tok/s), и baseline (~50 tok/s). Работа с ядрами (найти GLSL/spv decode-attention в
`src/vulkan/`), средний риск.

## Workstream 3 (большой, отдельный проект): prefill-attention для head size 512

34% GPU-времени прогона — `attn_decode g8192` (8.4 s из 24.8 s): prefill full-attn слоёв гоняет
decode-attention по строкам, потому что «no prefill attention kernel takes head size 512»
(комментарий в `gpu_prefill.rs`). Варианты: расширить tile-prefill ядро на hd=512 или разбить
головы. Потенциал prefill 660 → 900+ tok/s. Не начинать, пока не закрыты WS1/WS2.

## Инфраструктура сессии

- ai1 (prod+GPU): `ssh denis@192.168.0.10 "sudo -n jexec 7 sh -s" < script`; внутри jail нет git/rcctl/python3.
  Скрипты-шаблоны в `/tmp/opencode`: `ai1_step_e.sh` (бенч с trap-восстановлением prod),
  `ai1_prof.sh` (профиль MTP on/off), `ship_e.sh` (доставка бинарника), `ai1_health.sh`.
- Бенч: `g4bench PORT par prompt.txt 256`; правило: parallel prefill ≥ 150 tok/s иначе стоп;
  prod глушится только на время окна, trap-восстановление обязательно.
- Сборка: opencode jail, pkg rust 1.100.1, `cargo build --release` ~14 мин; тесты `cargo test --lib gemma4`
  (19 тестов, ~7 мин, включая `step_rows_matches_sequential`); доставка бинарника через ssh stdin,
  пересборки в ai1 нет.
- Профиль: `STRATA_VK_PROF=1` (+ `STRATA_VK_HOSTTIME=1`, `STRATA_VK_TRACE=file` для по-диспатчу);
  дамп — при graceful shutdown (SIGTERM → Drop бэкенда). `STRATA_G4_MTP_STATS=1` — статистика MTP.
- gemma4 требует явного `--mtp 1` вместе с `--mtp-model` (иначе MTP не включается).
- Процесс: ветка от `gemma4-gpu-mtp`, коммит шагами, пуш только по явной команде; решения/результаты
  — в agent-memory (теги `rustingstrata`, `gemma4`, …) и в `PLAN-GPU-RESIDENT.md`.