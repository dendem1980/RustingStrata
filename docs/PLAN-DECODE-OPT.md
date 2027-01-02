# План оптимизации decode (gemma4 resident) — для новой сессии

Составлен 2027-01-01 по итогам профиля verify (см. `PLAN-GPU-RESIDENT.md`, записи за 2027-01-01).
Ветка: `gemma4-gpu-mtp` (запушена в `dendem1980/RustingStrata`). Prod на ai1 — Qwen4, не трогать без окна.

## Текущие числа (бенч-эталон: gemma-4-26B, prompt 12825, 256 gen, resident, chunk 4096, par=1)

| конфигурация | результат |
|---|---|
| baseline, без MTP | 46.0 tok/s (шаг 21.7 ms) |
| MTP k=1 (GPU-драфтер) | 52.1 tok/s (WS1, 2027-01-01; до WS1 43.5, verify ~36–39 ms × 1.7 токена) |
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

## Workstream 1 (малый) — ВЫПОЛНЕНО 2027-01-01: батчить per-row диспатчи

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

**Результат (окно ai1 2027-01-01, коммит `6bc3a9d7`):** батчинг по per-slot-run — rope q/k, kv_store
и attn_decode_gq одним диспатчем на run (nt=len), порядок store→attn сохранён; WIDE-специализация
nt≥2 включилась сама (раньше была мертва: каждый ряд шёл с nt=1). **MTP par=1: 43.5 → 52.1 tok/s**
(+19.8%; цель 46–48 превзошена): verify ~37 → ~29.7 ms/проход (4431 ms / 149 drafts). Acceptance
70% (105/149) == baseline 1.7 ток/шаг — forward не изменился. par=2 nomtp (wall 48.32 vs 48.15 s)
и prefill (~660 tok/s) не тронуты — однорядные run идут как раньше. 19/19 `cargo test --lib gemma4`.
Профиль всего прогона: доминирует `attn_decode g8192` 35.5% (prefill hd=512 — WS3), WS1 его не касался.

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

Пометка после WS1 (2027-01-01): WS1 уже дал MTP ~52 tok/s и verify ~29.7 ms без работы с ядрами —
MTP-часть ожидания WS2 израсходована. Остаточная ценность WS2 — однорядный decode (baseline t=1
46 → ~50?, par≥2 nomtp) и, возможно, Further MTP; шаг «сначала замерить» остаётся в силе.

### Замер WS2 (окно ws2m, ai1, 2027-01-01; par=1, GEN=256, PROFILE=1)

Градиент однорядного attention (nomtp, `attn_decode g256`, nt=1, по 7710 вызовов на точку):
**68.1 µs @3655 / 101.9 @7487 / 143.3 @12825** → наклон **8.2 ns/позицию**, отсечка **~38 µs**
(диспатч+q+хвост). При 12825 скан ≈ 73% вызова → ветка плана «оверхед доминирует → батчить
диспатчи» **закрыта**: работа — в кернеле/параллелизме, не в батчинге.

Геометрия подтверждена по меткам профилера (`gN` = произведение workgroups): nh=16, nkv=2,
**hd=512** (PER=16; «rope pairs 64» = 128 вращаемых размерами), g=2 (лимит `G·hd ≤ 1024` при
rcp_d), ATT_SPLITS=32: `g256` = (16/2)·1·32, `g512` = (16/2)·2·32, `g8192` = nt=32 (prefill,
WS3). На nt=1 **четыре head-group workgroup'а на KV-head читают одни и те же K/V-строки — 4×
избыточность трафика**; head-group sharing при hd=512 упирается в регистры (acc[G·PER] = 128
float/lane при G=8; acc[64] — уже спилл-кейс по комменту в `Vk::attn`) — тупик без иной tiled-схемы.

Аномалия: verify `g512` (nt=2, WIDE) = 103.6 µs при том же контексте **быстрее**, чем `g256
(nt=1) = 143.3 µs, — вторая строка почти бесплатна (WIDE-загрузки + 512 vs 256 workgroup; L2
MI50 ~4 MB, значит дедупликация кэшем двух строк маловероятна — скорее occupancy/латентность).
Следствие: **row-shared scan (исходная идея WS2) даёт лишь ~+1.5–2 MTP tok/s** (verify-attention
12.9% прохода, делить на две строки почти нечего), baseline t=1 от разделения рядов не выигрывает
ничего. Бюджет @12825: nomtp шаг 23.6 ms (attn+merge 5.04 ms = 21%); MTP verify 29.7 ms (attn
3.83 ms = 12.9%), драфтер 2.92 ms/draft (attn ~30%). Деградация по контексту: nomtp
46.9 → 43.8 → 42.3 tok/s (3.6k → 7.5k → 12.8k), MTP 52.1 → 51.2 → 49.7.

### Решение (2027-01-01, пользователь): дешёвый occupancy-эксперимент вместо row-shared scan

Ключ `STRATA_ATT_SPLITS1` (backend.rs `att_splits1_mult`, по образцу `att_gqa_min`): для nt=1
dispath дробит ряд на `splits·mult` блоков вместо 32 (pz/sp2-сетка/merge берут значение;
частичные буферы gemma4 масштабируются; llama-ветка и CUDA не затронуты). Гипотеза: nt=1
недогружает GPU (256 workgroup против 512 у nt=2, где вызов быстрее) — удвоение splits должно
срезать ~143 µs без нового кернела; заодно эксперимент отвечает, стоит ли вообще кернельная
работа (если не поможет — WS2-кернелы закрываются дёшево). Помимо decode baseline выигрывает
драфтер (596 nt=1 вызовов на прогон). Риск: merge растёт с числом splits (24.7 µs @32);
порядок сложения partials меняется → acceptance может дрогнуть на ~1–2% (не bit-exact).
Окно ws2s: nomtp+mtp @12825 с `STRATA_ATT_SPLITS1=2`, контроль — ws2m/ws1p того же дня.
Урок окна ws2m: stem логов без режима коллидировал (mtp@4k/8k перезаписаны nomtp) — исправлено
`942f040f`, `0f36de71`; mtp-точки градиента потеряны, nomtp-градиента достаточно для решения.

### Результат окна ws2s (2027-01-01, `b2f90ae3`, STRATA_ATT_SPLITS1=2, par=1 GEN=256 PROFILE=1)

**Occupancy-гипотеза опровергнута.** nomtp @12825: `attn_decode` nt=1 g256 143.3 µs → g512
**156.8 µs (+9.4%)**, `attn_merge` 24.7 → **45.7 µs (+85%)**; decode 42.3 → **40.7 tok/s**.
mtp @12825: acceptance **70% → 62%** (98/157 — риск изменения порядка сложения partials
реализовался), MTP 49.7 → **47.4 tok/s** (verify 4856 vs ~4431 ms). 256 workgroup при nt=1 —
не ограничение: скан bandwidth-bound, лишние блоки только добавляют работу слияния.
**Вердикт: WS2 закрывается дёшево** — row-shared scan при bandwidth-bound скане почти не даст,
4× K/V-избыточность head-group'ов не лечится ни splits, ни register-tiling при hd=512.
Ключ `STRATA_ATT_SPLITS1` остаётся (default 1 = поведение не изменилось) как тестовая ручка;
применение выключено. Следующий кандидат — WS3 (`attn_decode g8192` 33.5% сессии / ~43%
prefill wall, TTFT).

## Workstream 3 (большой, отдельный проект): prefill-attention для head size 512

34% GPU-времени прогона — `attn_decode g8192` (8.4 s из 24.8 s): prefill full-attn слоёв гоняет
decode-attention по строкам, потому что «no prefill attention kernel takes head size 512»
(комментарий в `gpu_prefill.rs`). Варианты: расширить tile-prefill ядро на hd=512 или разбить
головы. Потенциал prefill 660 → 900+ tok/s. Не начинать, пока не закрыты WS1/WS2.

**Замер (ws2s_p1_nomtp, 25.1 s активного GPU-времени)** — prefill идёт двумя путями:
- SWA prefill (hd=256, окно 1024, 25 слоёв): `attn_prefill_tile` g2048 1.65 s + g272/g256 ~83 мс
  = **1.73 s (6.9%)**, ≈5.3 ns на пару query-key.
- full prefill (hd=512, 5 слоёв): fallback `attn_decode` nt=32 g8192 **8.41 s (33.5%)**, 4150
  вызовов × 2026 µs, ≈63 ns на запрос-слой — в ~12× хуже на запрос. Причина структуры: tile-ядро
  грузит K/V-тайл один раз на 32 задачи, а fallback сканирует каждый ряд отдельно с 4× K/V-
  избыточностью head-group'ов + merge на каждый вызов (237 мс).
- Эффективность на пару query-key сходится с оценкой плана: tile-темпом 5 full-слоёв × ~4.1e8
  пар дали бы ≈2.2–4 s вместо 8.41 s → prefill wall 19.4 → ~13–14 s → **660 → ~900–970 tok/s**.

**Решение: вариант A — расширить `attn_prefill_tile` на hd=512** (не разбивать головы). Дёшево,
потому что LDS-бюджет не меняется: тайл всегда 8192 f16 (`BK = 8192/HD` → при HD=512 BK=16,
`sk/sv[2048]` uvec2 = те же 32 KB; MI50 64 KB LDS, 1024 invocations проходит гейт `dp_tile`).
Ядро уже параметризовано `HD`/`PER`/`ROW_U2`/`BK` как spec-константы; добавлена специализация
**PER==16** (qv2/qv3/acc2/acc3 по 16 float на lane, +3 dot и +3 FMA в цикле, TQ-поворот).

**Реализация за env-ключом** (решение пользователя — переключать fallback/tile в окне):
- `attn_prefill_tile.comp`: PER==16 (HD=512) во всех PER-точках — Q-загрузка, dot, рескейл,
  V-аккумуляция, TQ, вывод. Шейдер компилируется (main + NO_FP16), .spv перегенерированы.
- `backend.rs`: трейт-метод `attn_prefill_hd_ok(hd)` (default 64|128|256).
- `vulkan/mod.rs`: `attn_prefill_hd_ok` = … || (hd==512 && !coop && dp_tile && !llama);
  `attn_prefill_m` принимает hd=512 → `attn_prefill_tile`, гейт XMX исключает 512.
- `gpu_prefill.rs`: ветка full-attn при `STRATA_G4_PREFILL_TILE=1` && `attn_prefill_hd_ok(hd)`
  зовёт `attn_prefill_m(win=0, step=абсолютный)` вместо цикла `attn_decode_gq` по 32 строки —
  исчезают partials и merge на prefill. Иначе — прежний fallback.

**Сверка с qwen4exp** (общий GPU-путь `gpu_model/prefill.rs:1452`): у qwen4exp hd=256 у всех
слоёв, весь prefill-attention уже на `attn_prefill_m` (tile), decode-fallback нет — это и есть
целевое состояние. наш вызов — чистое подмножество их вызова (qg=0, qm=0, mw=0, sink=0);
обработка не-SUPPORTED-бэкендов совпадает с их bail на hd∉{64,128,256}. Gather-кернель (QSA)
gemma4 не нужен — dense-скан обязателен. Единственное расхождение: qwen4exp никогда не допускает
decode-fallback на prefill, а мы пока прячем tile за env-ключом; после замера и подтверждения
acceptance можно сделать default и удалить цикл fallback для dp_tile-устройств.

**ЛDS-бюджет подтверждён**: 32.13 KiB/WG (K+V-тайл ровно 32 KiB + 132 B QSA-масок), не зависит
от HD — WS3 не регрессирует occupancy (1 WG/CU на MI50, как у hd=256 пути; 2 WG не влезают в
64 KiB из-за 132 B — отдельный кандидат, не WS3). `cargo test --lib gemma4` 19/19,
`cargo test --lib spv_smem` 6/6 (hd=512 assert). Код закоммичен: 48080e75 / 7dae6252 / 3575f937.

**Результат (окна ws3t/ws3f, 2027-01-01, A/B на одном бинарнике, prompt 12825): ОТРИЦАТЕЛЬНО.**
- prefill: tile 578 tok/s (wall 22.2 с) vs fallback 663 (19.4) — tile медленнее на ~13% wall.
- acceptance 70% → 58% (f16-округление P), mtp-decode 49.9 → 46.3 tok/s.
- атрибуция (nomtp): full-attn fallback `attn_decode g8192` 8381 мс + `attn_merge g512` 234 мс
  ≈ 21 ns/пару; tile hd=512 ≈ 11.4 с ≈ 28 ns/пару (g2048 6.25 с/85 + g1366 3.58 + g684 2.22 +
  g268 1.02; slice-геометрии = адаптивный бюджет при pos>8192). SWA hd=256 не задет (g2048
  1651 мс одинаково в обоих окнах).
- ошибка оценки: темп 5.3 ns/пару взят с hd=256 SWA-тайла (окно 1024 — K/V в L2); корректная
  база — long-scan fallback (21 ns/пару). Tile hd=512 платит: BK=16 → вдвое больше тайлов →
  вдвое больше per-tile overhead (2 barrier, rcp_d = double-division на W64, рескейл),
  регистровое давление qv[16]+acc[16] → VGPR-спиллы.

**Вывод/решение**: ветка tile остаётся за env-ключом (по умолчанию off — fallback остаётся
дефолтом на MI50); переделка PER==16 (меньше тайлов/overhead, VGPR) — отдельный кандидат, если
prefill станет узким местом снова. WS3 закрыт как «измерено — отрицательно».

## q8_0 KV-кеш — измерено (окно q8f/q8t, ai1, 2027-01-01): ОТРИЦАТЕЛЬНО на ~13k контексте

A/B на одном бинарнике (HEAD `37fde790`), `STRATA_KV_K=q8 STRATA_KV_V=q8` (режим 1 = q8_0),
prompt 12825, 256 gen, par=1, PROFILE=1. Сравнение с f16-эталоном (ws3f/ws3t):

| конфигурация | prefill | decode nomtp | decode MTP | acceptance |
|---|---|---|---|---|
| f16 KV, fallback (эталон) | ~660 tok/s | ~42–46 | 52.1 | 70% |
| q8_0 KV, fallback (`q8f`) | 562 | 44.9 | 40.9 | 67% (102/152) |
| q8_0 KV, tile (`q8t`) | 585 | 44.9 | 43.9 | 56% (91/163) |

**Вывод**: q8_0 KV — чистый минус на этом контексте: prefill −13%, MTP-decode −21%, acceptance −3 п.п.
Причина — де квантизация K/V инлайн в ядрах (`ldkv4`, KV_MODE spec 15) стоит дороже, чем экономит
вдвое меньший объём байт, при коротком скане (~13k); плюс смещённая Numerics роняет acceptance MTP.
KV-квантование выстрелит лишь на длинном контексте (32k+), где KV-полоса станет узким местом.
Побочно: под q8 tile чуть обогнал fallback (585 vs 562 prefill; 43.9 vs 40.9 MTP) — наоборот f16,
где tile был хуже; но acceptance у tile по-прежнему ниже (56% vs 67%). Дефолт KV остаётся f16.

### Почему par=1 (~50 tok/s) и par=2 (~15–18) — разбор (2027-01-01)

Три наложенные причины (не квант). **Важно (уточнение):** gemma4 `serve --parallel` использует
выделенный планировщик (`gemma4::serve_par` + `sched.rs`), который **поддерживает MTP в
параллельных запросах** (aux MTP-GGUF передаётся в scheduler; на раунд драфтится и верифицируется
пара `[next,draft]` на слот, батчем в один `step_rows`). Ограничение `resolve_flags` в
`main.rs` (`--parallel {p} and --mtp {mtp}: not supported together`) относится к generic runner-пути,
а не к gemma4 `serve_par`. При этом по замерам PLAN-GPU-RESIDENT par=2 MTP чистого выигрыша не дал:
48.15 s nomtp vs 49.5 s MTP (acceptance на том прогоне ~40%, драфтер 391 ms съел выигрыш).

1. **MTP даёт +~20% только там, где acceptance высокий и verify дешёвый**: par=1 MTP = 52.1 tok/s
   (1.7 токена/verify, acceptance 70%) против ~42–46 baseline. На par=2 тот же MTP по факту не
   ускорил wall-time (см. выше), поэтому «параллельно в 2 запроса» видится примерно как два
   baseline-потока без нетто-выигрыша от спекуляции.
2. **Двойной prefill съедает wall-time**: два промпта по 12825 → ~39 s из 48 s wall при ~660 tok/s
   агрегата; пока кормятся, `STRATA_G4_PREFILL_SHARE=0.5` отдаёт половину бюджета раунда под prefill
   и decode обоих потоков ползёт. Задокументированное par=2 nomtp: 48.15 s wall, agg 17.8 tok/s
   (~9 tok/s на поток).
3. **Строки не масштабируются на MI50**: decode-attention (35% GPU) и moe (20%) растут ~1.5× на t=2
   против t=1 (по-рядный скан KV, без амортизации) — даже чистый par=2 decode не удваивается.

Квант — не рычаг: веса уже Q4_K; более низкий квант дал бы ~10–15% только на dense+moe (~46%
decode-GPU), а attention (35%) читает KV; реальные рычаги — по-рядный скан decode-attention и
~5 мс хостового зазора на раунд (цель WS4/далее).


## WS4 (2027-01-01, в работе): BK=8 + ping-pong double-buffer tile (hd=512) за env-ключом

Цель: убрать лишний барьер/простой на тайл в `attn_prefill_tile` (gemma4 full-attn hd=512).
Базовый путь (qm==0) имеет 2 барьера на тайл (sync перед загрузкой + sync после загрузки);
вычисление не перекрыто с загрузкой следующего K/V тайла.

### WS4.1 — ping-pong (основной кандидат)
- Новый spec constant `DBUF` (`constant_id = 2`, default 0).
- `DBUF=1` (только `hd==512`, `qm==0`): `BK` делится пополам (16 → 8), `TILE_U2` = 1024 uvec2.
  Два буфера K/V по 1024 uvec2 помещаются в те же `shared uvec2 sk[2048], sv[2048]` (LDS 32 900 B,
  без изменения; 1 WG/CU на MI50 сохраняется).
- Структура: prologue load тайла `k_start` в buf0 + barrier; затем цикл: prefetch `next` в `buf^1`
  (без барьера), compute текущего `buf`, один `barrier()`, flip. Итого 1 barrier/тайл + скрытие
  латентности загрузки.
- Host gating (`src/vulkan/mod.rs`, dp_tile hd==512 ветка): `STRATA_G4_PREFILL_TILE_PP=1` →
  spec `[0, 512, 1]`, `ensure!(qm == 0)`. Отдельный env-ключ (не связан с `STRATA_G4_PREFILL_TILE`).
- Ограничения: только qm==0 (gemma4 full-attn prefill), только tile path (не dotk/xmx/coop).
- Нюанс: в DBUF пути нет `continue` (сломал бы чётность ping-pong); compute гейтится по
  `live && r_lo < r_hi`, барьер выполняют все треды.

Статус реализации:
- [x] shader `src/vulkan/shaders/attn_prefill_tile.comp`: DBUF spec + `load_tile()` + ping-pong loop.
- [x] SPV regen (локальный glslc shaderc v2026.4, только tile): `attn_prefill_tile.spv`,
  `attn_prefill_tile_nofp16.spv`.
- [x] host: `attn_prefill_m` передаёт `[0,512,1]` под `STRATA_G4_PREFILL_TILE_PP=1` (+ ensure qm==0).
- [x] `spv_smem` тест: DBUF=1 даёт тот же LDS, что DBUF=0 (hd=512, все KV mode).
- [x] `cargo test --lib spv_smem --release`: 6 passed.
- [x] `cargo test --lib gemma4 --release`: 19 passed.
- [x] ai1 window A/B (`ws4ab`, 2027-01-02, 26B Q4_K, prompt 12825, 256 gen, par=1, PROFILE=1, Vulkan MI50).

**Результат WS4.1 (PP) — НЕЙТРАЛЬНО (нет измеримого эффекта):**

| режим | prefill | decode nomtp | decode MTP | acceptance | attn_prefill_tile g2048 | barrier_gap |
|---|---:|---:|---:|---:|---:|---:|
| base tile | 578.3 tok/s (22.18s) | 42.10 | 45.78 | 58% (93/161) | 6239 ms | 226 ms |
| PP | 578.2 tok/s (22.18s) | 42.33 | 46.02 | 58% (93/161) | 6238 ms | 227 ms |
| 2WG | 577.4 tok/s (22.21s) | 42.09 | 45.87 | 58% (93/161) | 6238 ms | 227 ms |

Вывод: PP и 2WG не дали отличия от baseline tile (в пределах шума). Для PP это объяснимо
арифметикой: BK halved (16→8) удваивает число тайлов, а 1 barrier/тайл × 2N тайлов = тот же
суммарный barrier count, что 2 barriers/тайл × N; плюс prefetch не дал выигрыша (load latency
уже скрыта / не лимитирует). Для 2WG барьерный бюджет вырос бы в 2×, но barrier_gap и так ~0.8%
GPU-времени — разница теряется в шуме; occupancy-выигрыш не проявился. Числа tile подтверждают,
что tile path активен (578 tok/s, acceptance 58% как в WS3). Ветки остаются env-gated (default off).

### WS4.2 — 2 WG/CU / VGPR (отдельный env-ключ)
- Проблема: `attn_prefill_tile` 32 900 B LDS/WG → 1 WG/CU на MI50 (64 KB/CU). Это ограничивает
  latency hiding.
- **WS4.2a (измерено, нейтрально):** `STRATA_G4_PREFILL_TILE_2WG=1` (spec id 3, `WG2=1`) — BK=8 single-buffer,
  один K/V буфер (`sk/sv[1024]`), LDS ~16.4 KB/WG → цель 2 WG/CU. Результат: без эффекта (см. таблицу WS4.1);
  `_barrier_gap` был всего ~0.8% GPU-времени, так что occupancy не лимитировал.
- Кандидат B (wave64-заметка, отложен): VGPR pressure (цель <=96–128 для 2 wave/SIMD), 2D lanes / half-wave +
  DPP-reduction, dwordx4 loads, swizzle WG; packed f16 (`v_pk_fma_f16`) — только по профилю конкретного hot-kernel
  и с проверкой ISA/VGPR. Не для prefill tile (там barrier/occupancy не лимитирует).
- Статус WS4: закрыт как измерено/нейтрально; ветки PP/2WG остаются env-gated (default off).

## WS5+ (следующие варианты, приоритезировано; measure-first)

Профиль-опора (ws4ab, MI50, 26B Q4_K, 12825+256, par=1, tile on): `attn_prefill_tile` 22.6% (g2048) + 24.7% (g1366/g684/g268/g272/g256);
`attn_decode g256` 4.0% полного смешанного прогона; `_barrier_gap` 0.8%; `hosttime` 472 long flushes,
ожидание GPU 59.3 ms/flush, host work between flushes 3.1–4.9 ms/flush (~2.3 s host overhead за прогон).
llama.cpp Vulkan (ggml-vulkan) ориентиры: граф батчится в мало submit; flash-attn имеет scalar/prefill/decode/split-k
варианты, mask-opt skip, D_split, shmem staging, quantized KV dequant; coopmat пути для MI50 не применимы.

### WS5 (высокий приоритет, низкий/средний риск): host submission batching
- **Гипотеза:** 472 flush * ~4.9 ms host work = ~2.3 s overhead; уменьшение числа submit/flush уменьшит wall.
- **WS5.1 измерено (2027-01-02, ai1 ws5a, fallback, PROFILE=1):**
  - nomtp: 428 long flushes (>5ms), 58.73 ms GPU wait/flush, 4.51 ms host work/flush; total waits 899, sync calls 268, flush() calls 1640.
  - mtp:   327 long flushes, 72.06 ms GPU wait/flush, 8.68 ms host work/flush; total waits 997, sync calls 163, flush() calls 1793.
  - Смысл: ~1 sync/токен декода (ожидаемо: readback logits/hidden), плюс prefill sync; много flush() вызовов no-op/не-long. Узкое место — host prep 4.5–8.7 ms между long flush (GPU idle в это окно) и сам сериализованный sync-per-token.
- **WS5.2a (`09891e60`):** no-op `flush()` skip (нет cur/tcur/queued/busy) — безопасный hygiene; снижает только no-op flush count.
- **WS5.2b (`a5cf69eb`, env `STRATA_G4_GRAPH_DECODE=1`, default off, эксперимент):** graph replay steady-state decode `step_rows` (resident, no DUMP, steady GQA). Step уже indirect (shader читает pos из буфера по адресу push-const) — shader changes не нужны. A/B ws5gg (ai1, 2027-01-02, fallback, PROFILE=1) vs ws5a:
  - nomtp: prefill 658.1 / decode 39.67 tok/s, 426 long flush, 60.24 ms wait, 5.13 ms host work, total waits 899, sync 268, flush 899 (ws5a 665.8 / 42.15, 4.51 ms host work, flush 1640).
  - mtp:   prefill 659.2 / decode 46.99 tok/s, accept 70% (105/149), 327 long flush, 75.29 ms wait, 4.03 ms host work, total waits 997, sync 163, flush 997 (ws5a 662.4 / 49.75, 8.68 ms host work, flush 1793).
  - **Результат: нейтрально/шум.** Long flush/wait count не изменились (ограничение = sync/readback per token). Flush count упал за счёт WS5.2a no-op skip. Graph replay не дал измеримого wall/tok/s выигрыша; MTP host-work между flushes ниже, но GPU wait выше и tg ниже — в пределах шума.
- **Статус WS5:** на текущем 13k/26B decode пути реальный лимит — обязательный per-token sync+readback (logits/hidden). Дальше имеет смысл только вариант (в) overlap/pipelining с перестройкой семантики sampling (спекулятивно/двойная буферизация), риск высокий; либо переходить к WS6.

### WS6 (средний приоритет): prefill hd=512 tile-vs-fallback root cause — РЕШЕНО (2027-01-02)
- **A/B (ai1, MI50, 26B Q4_K, 12825+256, par=1, PROFILE=1):**
  - fallback (`STRATA_G4_PREFILL_TILE=0`, ws5a): prefill 665.8/662.4 tok/s, nomtp 42.15 / mtp 49.75 tok/s, **accept 70% (105/149)**.
    Prefill-attn cost: `attn_decode g8192` 8306 ms (4150 calls, 2.0 ms/call) + small `attn_prefill_tile` g2048/g272/g256 1755 ms = **~10.06 s**.
  - tile (`STRATA_G4_PREFILL_TILE=1`, ws4ab base): prefill 578.3 tok/s, nomtp 42.10 / mtp 45.78 tok/s, **accept 58% (93/161)**.
    Prefill-attn cost: `attn_prefill_tile` g2048 6239 ms + g1366 3577 ms + g684 2219 ms + g268 1022 ms = **~13.06 s** (bigger chunks, fewer but heavier calls).
- **Root cause:**
  1. **Форма/арифметика ядра, не occupancy:** tile kernel (hd=512, BK=16, 2-pass 32-key sub-tile, LDS staging) даёт +3.0 s prefill-attn на этом окне. WS4 показал barrier/occupancy не лимит (barrier_gap 0.8%, PP/2WG нейтральны).
  2. **Численный сдвиг:** tile rounds P/V path to f16 (`attn_prefill_tile.comp`), fallback decode-attn path даёт другую аккумуляцию; acceptance падает 70% → 58%, что бьёт по MTP.
- **Решение:** оставить fallback дефолтом (`STRATA_G4_PREFILL_TILE` default off). Tile не инвестировать дальше на MI50/gfx906 для hd=512; альтернативный путь для ускорения prefill — не этот kernel-form.

### WS7 (низкий приоритет сейчас): decode attention split-K / decode-specialized kernel
- **Гипотеза:** split-K reduce (как `flash_attn_decode_phase_1/2` + `split_k_reduce` в llama.cpp) может помочь на
  длинном контексте.
- **Факт:** WS2 уже показал нейтрально на 4 rows/KV-head (bandwidth-bound, координация съела выигрыш). На 13k не брать.
- **Когда вернуться:** 32k+ контекст, или decode-heavy профиль покажет KV-scan bandwidth лимитом с низкой occupancy.

### WS8 (точечно, после профиля): wave64/matvec micro-opts для decode hot kernels
- **Кандидаты (из wave64 заметки, gfx906):** 2D lane layout / half-wave, DPP-reduction, dwordx4 loads, контроль VGPR
  (цель <=96–128 для 2 wave/SIMD), swizzle WG, packed `v_pk_fma_f16` (проверять ISA/дизассемблером).
- **Применять к:** `attn_decode`, `gemm_f_dp/gemmi_dp`, moe/combine hot kernels по реальному decode-профилю; не к tile prefill.
- **Гейт:** каждый вариант за env-key + A/B + корректность; только после измерения конкретного ядра.

### Не делать сейчас
- KV q8_0/q4 quant при ~13k (измерено: net loss, accept падение) — вернуться на 32k+.
- Дальнейшие barrier/occupancy твики prefill tile (WS4 нейтрален).
- MTP k=2 / re-pack / Option A/C (закрыто планом).

## Топология и оборудование (проверено 2027-01-01: `jls` + `ifconfig` внутри джейлов)

**Хост free1** @ 192.168.0.10 (единственный IP хоста) — FreeBSD 15.1-RELEASE-p5,
Intel Xeon E5-2680 v4 @ 2.40GHz (28 потоков), 64 GiB RAM, NVMe.
GPU: **AMD Vega 20 [Radeon Instinct MI50] 32 GiB** (vgapci0@pci0:5:0:0, device 0x66a1),
wave64, поддерживает fp16; в джейлах виден как `/dev/dri/card0` + `renderD128`.

Джейлы на free1 (JID выдаются при загрузке в порядке старта и могут меняться после
перегрузки — **всегда резолвить по имени**, рецепт ниже):

| джейл | JID* | IP* | роль |
|---|---|---|---|
| `opencode` | 6 | 192.168.0.9 | сборочный хост: репозиторий `/root/RustingStrata`; GPU-тестов здесь нет |
| `ai1` | 7 | 192.168.0.35 | **prod** (`rustingstrata` :8080, Qwen4) + GPU-тесты |

\* на текущую загрузку 2027-01-01. Легко спутать: джейл `ai` (JID 4, 192.168.0.34) ≠ `ai1`;
джейл `postgres` не vnet — его `ifconfig` показывает IP хоста. Внутри джейла ai1 нет
git/rcctl/python3 — только `service rustingstrata {start,stop,status}`, `curl`, `awk`, `sh`, `cc`.

### Рецепт: JID по имени джейла

`jls` на free1 **не поддерживает** фильтры `name=`/`jid=` (`unknown parameter`). Имя —
предпоследняя колонка `jls` (последняя — путь), поэтому пустая колонка IP ничего не сдвигает:

```sh
JID=$(ssh denis@192.168.0.10 jls | awk '$(NF-1)=="ai1"{print $1}')
ssh denis@192.168.0.10 "sudo -n jexec $JID sh -s" < /tmp/opencode/x.sh
# сверка джейла по IP:
ssh denis@192.168.0.10 "sudo -n jexec $JID ifconfig" | grep 'inet '
```

- JID не хардкодить ни в каких скриптах — резолвить по имени каждый запуск (в
  `docs/scripts/ai1_run.sh`, `ai1_ship.sh`, `ai1_jid.sh` это уже сделано).
- `jexec` без `sudo -n` → `Operation not permitted`.
- Мнемоника «opencode 9 / ai1 30» — это последние октеты IP (opencode = 192.168.0.**9**,
  ai1 = 192.168.0.**35**), а не JID.

## Сборка и тестирование (хост сборки — джейл `opencode`)

Репозиторий `/root/RustingStrata`, ветка `gemma4-gpu-mtp`; rustc/cargo **1.100.1**
(сверять `rustc --version`; ставился только пакетами, без rustup).

- `cargo check` — быстрая проверка типов;
- `cargo build --release` — ~14 мин, бинарник `target/release/rustingstrata` (~216 MB);
- `cargo test --lib gemma4` — 19 тестов, ~7 мин (включая `step_rows_matches_sequential`
  — сверку `step_rows` с последовательным `step`);
- долгие сборки/тесты — в фон с логом (рецепт csh №4), мониторить `tail`/`grep`;
- GPU в сборке и юнит-тестах здесь не участвует; GPU-тесты — только на джейле `ai1`,
  в окне с автореставром прода. На ai1 пересборок нет — бинарник доставляется.

## Скрипты тестирования (канонические, в репозитории: `docs/scripts/`)

| скрипт | где выполняется | назначение |
|---|---|---|
| `ai1_jid.sh [имя]` | opencode | JID джейла по имени (default `ai1`) |
| `ai1_ship.sh [bin]` | opencode | доставка бинарника + `g4bench.c` на ai1:`/tmp/g4p` (через ssh stdin) |
| `ai1_run.sh <скрипт> [KEY=VAL…]` | opencode | выполнить любой скрипт внутри джейла `ai1`; env-значения без пробелов (разделитель — запятая) |
| `ai1_jail_test.sh` | ai1 | стандартное окно: предпроверки → стоп прода → прогоны бенча → **trap-восстановление** + health |
| `ai1_health.sh` | ai1 | здоровье прода (безопасен в любой момент, ничего не трогает) |
| `g4bench.c` | — | исходник бенч-клиента (в джейле компилируется `cc -O2 -pthread`) |

Использование:

```sh
# 1. собрать и доставить
cargo build --release
sh docs/scripts/ai1_ship.sh target/release/rustingstrata
# 2. окно: par=1 MTP, затем par=2 без MTP
sh docs/scripts/ai1_run.sh docs/scripts/ai1_jail_test.sh TAG=ws1 RUNS=1:mtp,2:nomtp
# с профилем ядер (STRATA_VK_PROF):
sh docs/scripts/ai1_run.sh docs/scripts/ai1_jail_test.sh TAG=ws1p RUNS=1:mtp PROFILE=1
# 3. здоровье прода
sh docs/scripts/ai1_run.sh docs/scripts/ai1_health.sh
```

Гарантии `ai1_jail_test.sh`: предпроверки **до** остановки прода (бинарник, g4bench,
промпт); восстановление прода на **любом** пути выхода (`trap EXIT`), затем status +
health + маркер `/tmp/g4p_done`; правило parallel prefill ≥ 150 tok/s (`prefill_stream`
и `min_pp`) — при нарушении окно завершается досрочно, но prod всё равно поднимется.
Прочее окружение окна: `STRATA_G4_RESIDENT=1`, `STRATA_G4_CHUNK=4096`,
`STRATA_G4_MTP_STATS=1`, порт 8099, ключ `sk-g4bench`, ctx 16384, vram-margin 1024.

## Инфраструктура сессии (остаточное)

- Бенч: `g4bench PORT par prompt.txt GEN`; печатает `SUMMARY … prefill_stream=… agg_tg=… wall=…`.
- Профиль: `STRATA_VK_PROF=1` (+ `STRATA_VK_HOSTTIME=1`, `STRATA_VK_TRACE=file` для
  по-диспатчу); дамп — при graceful shutdown (SIGTERM → Drop бэкенда).
- gemma4 требует явного `--mtp 1` вместе с `--mtp-model` (иначе MTP не включается).
- Процесс: ветка от `gemma4-gpu-mtp`, коммит шагами, пуш только по явной команде;
  решения/результаты — в agent-memory (теги `rustingstrata`, `gemma4`, …) и в
  `PLAN-GPU-RESIDENT.md`.

## Рецепты csh (оболочка на рабочей машине по умолчанию — csh, не bash)

Общие правила, выстраданные за фазу MTP. Коротко: `2>&1` в csh не существует, многострочное — только
через скрипт-файл, кавычки — без вложенности.

1. **Никогда `cmd 2>&1 | ...`** — csh ответит `Ambiguous output redirect`. Вместо этого:
   - stdout+stderr в пайп: `cmd |& tail -40`
   - stdout+stderr в файл: `cmd >& /tmp/opencode/out.txt` (перезапись: `>&!`)
2. **Нужен sh-синтаксис (сложные пайпы/редиректы) — обернуть:** `sh -c 'cmd 2>&1 | tail -40'`.
   Внутри одинарных кавычек — всё, что угодно, кроме самих одинарных кавычек.
3. **Многошаговые команды — не одной строкой, а скриптом:** записать в `/tmp/opencode/x.sh`
   (инструментом записи файла, не heredoc) и выполнить `sh /tmp/opencode/x.sh`.
   Для удалённого запуска JID резолвить по имени джейла (рецепт выше), затем:
   `ssh denis@192.168.0.10 "sudo -n jexec $JID sh -s" < /tmp/opencode/x.sh`.
4. **Длинные прогоны — в фон с логом**, мониторить простыми `tail`/`grep`/`ps`, а не сложным пайпом:
   перенаправить вывод в `/tmp/opencode/*.out` и смотреть хвост.
5. **Heredoc в csh:** терминатор должен совпадать с открывающим делмитером **символ в символ**.
   - `cat << EOF` … `EOF` — ок (но csh-расширения внутри работают!);
   - `cat << "EOF"` … `"EOF"` — ок: кавычки отключают расширения, и на терминаторе кавычки
     обязательны (`"EOF"`, а не `EOF`);
   - `cat << 'EOF'` … `EOF` — **ОШИБКА**: csh ждёт терминатор `'EOF'` (с кавычками), и голая `EOF`
     его не завершает — содержимое утекает в stdin. Так не писать.
   Для нетривиального содержимого — вообще не heredoc, а инструмент записи файла.
6. **Кавычки в ssh-строках:** внутри `"sudo -n jexec $JID sh -s …"` не должно быть вложенных
   двойных кавычек и `2>&1`; вся сложность — в скрипте, передаваемом по stdin (п. 3).
   Одиночные кавычки внутри двойных допустимы.
7. **Многострочный commit-message:** `git commit -F /tmp/opencode/msg.txt` (файл записать заранее),
   а не `-m "…\n…"`.