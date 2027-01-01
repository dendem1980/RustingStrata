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

## Workstream 3 (большой, отдельный проект): prefill-attention для head size 512

34% GPU-времени прогона — `attn_decode g8192` (8.4 s из 24.8 s): prefill full-attn слоёв гоняет
decode-attention по строкам, потому что «no prefill attention kernel takes head size 512»
(комментарий в `gpu_prefill.rs`). Варианты: расширить tile-prefill ядро на hd=512 или разбить
головы. Потенциал prefill 660 → 900+ tok/s. Не начинать, пока не закрыты WS1/WS2.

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