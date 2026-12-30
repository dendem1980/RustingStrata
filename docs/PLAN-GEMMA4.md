# План разработки: gemma4 — continuous batching + MTP

Ветка: `gemma4-parallel`. Источник: `src/gemma4/{mod,forward,mtp,sched}.rs`, `src/main.rs` (`Runner::OwnPar`, `serve_own_par`), `src/serve.rs` (`OwnParHandle`).

Состояние на 2026-12-29 (порт на v1.9.1, Path B — host path): старый `gemma4-parallel` (base v1.4.6-39, tip `eb457268`, сохранён как `gemma4-parallel-v146`) отстал от prod `v1.9.1` на 1354 коммита и мерил host fallback против resident baseline. Ветка reset на `v1.9.1` (`5090dc56`); фазы 1–5 перепортированы в v1.9.1 host path gemma4 (resident GPU path остаётся single-slot и отдельной задачей). Цель этого порта — корректность/функциональность (`--parallel`, MTP) и измеримый выигрыш относительно v1.9.1 host baseline (~58.1 pp512 / 14.4 tg64), не resident 705/54.9.

Ориентир дизайна MTP — vLLM: Gemma 4 assistant-чекпойнты подключаются как `method: "mtp"` (`Gemma4MTPModel`), делят контекст с target, старт с `num_speculative_tokens=1`. llama.cpp — общий draft-механизм без отдельного Gemma4-MTP режима.

## Фаза 0. Подготовка и фиксация контракта — выполнена, см. `docs/GEMMA4-MTP-FORMAT.md`

- [x] 0.1 Аудит MTP-артефактов: arch `gemma4-assistant`, 4 слоя, Q-only внимание (нет `attn_k/v`), KV читаются из кэша target (sliding-слои → target-слой 28, full → 29); свой lm_head 1024-размерности; вход `concat(target_embd 2816, hidden 2816) → pre_projection → 1024`.
- [x] 0.2 Контракт MVP: text-only, `parallel` 1→4, MTP k=1 старт; vision и MTP>1 — позже.
- [x] 0.3 Baseline-метрики (26B MoE, resident): pp512 705.5 / tg64 54.9 (c1024).
- [x] 0.4 Решение: отдельный `Gemma4Mtp` (`src/gemma4/mtp.rs`); CLI/конфиг `--mtp`/`--mtp-model` переиспользовать. Ассистенту не нужен собственный KV — упрощает Фазу 5.

## Фаза 1. Per-slot состояние (рефакторинг без смены поведения) — выполнена (`c81aee49`, `69464dae`)

- [x] 1.1 `struct SlotState { toks, caches }`; `Gemma4Model.slots: Vec<SlotState>` (длина 1).
- [x] 1.2 API на явный слот: `prefill_slot/step_slot/reset_slot`; публичные `prefill/step/reset` — обёртки slot 0.
- [x] 1.3 SWA-слои — кольцевой буфер на `window` токенов на слот; full-attention — полный ctx.
- [x] 1.4 Проверка: `cargo test`, greedy при `parallel=1` бит-в-бит == baseline.

## Фаза 2. Батчевый decode `step_batch` (ядро continuous batching) — выполнена (`a7831380`)

- [x] 2.1 `step_batch(&mut self, items: &[(slot, tok)]) -> Vec<(next, Option<logits>)>` — один проход по весам на N токенов (row-matvec уже есть в `deepseek::mat`).
- [x] 2.2 Attention per-slot на CPU, rayon по (slot, head); SWA-кольцо учитывать в позициях.
- [x] 2.3 MoE: группировка токенов батча по экспертам (вес эксперта читается один раз на батч).
- [x] 2.4 Prefill пока последовательный per-slot.
- [x] 2.5 Проверка: N=1 бит-в-бит == `step`; N=2–4 согласовано с поштучным (`step_batch_matches_slot_by_slot`).

## Фаза 3. Встраивание в планировщик слотов — портировано на v1.9.1 (CPU/unit/smoke OK; bench pending)

Реализация отступила от плана 3.1 в лучшую сторону: вместо диалога по протоколу `serve_slots`
поток gemma4 сам владеет моделью и слотами (`Runner::OwnPar` + `serve_own_par`), а серверный
поток только раздаёт запросы по потокам на каждый; общие `main.rs`/`serve.rs` правки точечные.

- [x] 3.1 Интерфейс: `gemma4::serve_par` → `serve::OwnParHandle` (`Fn + Send + Sync`); планировщик `src/gemma4/sched.rs` (очередь `Job`, `step_rows`/`step_batch` раунды, `Cancel`, prefix-reuse LRU, cvec switch reset, projector-emb reuse guard). B (общий trait slot-движка) — позже.
- [x] 3.2 Убрать hardcode `slots=1` для gemma4 — `--parallel` действует для `Runner::OwnPar` (gemma4 host path); fit по памяти не автоматический (слот = `--parallel` как есть).
- [x] 3.3 Continuous-поведение: очередь `pending`, назначение слота (prefill-reuse → LRU), prefill между decode-шагами, `Cancel` при обрыве/stop-string, prefix-reuse per-slot. Gather-окно `Job::Step` не нужно (свой поток).
- [x] 3.4 Очередь single-request (`Queued`) для OwnPar обходится: `serve_own_par` раздаёт запросы сразу (расписание внутри gemma4).
- [ ] 3.5 MVP-ограничения: vision путь сохранён (mmproj/video передаются в `serve_par`); `--slot-save/restore` не трогал; resident GPU path остаётся single-slot.
- [x] 3.6 Проверка: v1.9.1 `cargo check --release --lib/--bin` OK; `STRATA_G4_CPU=1 cargo test --release --lib gemma4` = 14 passed (включая `step_batch_matches_slot_by_slot`, `step_rows_matches_sequential`). Ai1 smoke host path — выполнено (см. «Результаты ai1»); бенч-матрица — выполнено 2026-12-30 (см. «Бенч-матрица ai1»).

## Результаты ai1 (2026-12-29, host path, 26B-A4B Q4_K_XL, MI50/VEGA20 32GB, jail 6)

- Smoke `--parallel 2` (без MTP): одиночный запрос корректен; 2 конкурентных запроса завершены (wall 5 s), оба ответа корректны. Prod восстановлен.
- Smoke `--parallel 4` + MTP (head Q8_0): 4 конкурентных запроса, все ответы корректны (primes `2,3,5`; `17*23`→`391`; счёт `1..10`; цвета), wall 9 s; acceptance 50–100% (`STRATA_G4_MTP_STATS=1`).
- Serial lossless (26B, ai1): без MTP vs `--mtp 1` — 4/4 вопроса идентичны (контент + prompt_n 18/29/22/20) → **LOSSLESS**; acceptance 50–100%.
- Local E2B (CPU): MTP serial LOSSLESS, acceptance 77–81%; длинный префилл >512 (SWA) без паники после фикса `1cfc5be8`.
- Заметка о тестовой обвязке: первый «проигрыш» serial был багом smoke-скрипта — `ssh host sh -s a b "prompt с пробелами"` ре-токенит аргументы удалённым shell'ом, промпт урезался до первого слова (все prompt=14 токенов = шаблон+1 слово). Сервер работал корректно; в скриптах промпты передаются только внутри heredoc (исправлено в `gemma4-bench-ai1.sh` — vars-файл + гердоки).

## Бенч-матрица ai1 (2026-12-30, host path, полная 26B, binary ветки R2 `a900449b`)

6 конфигураций (parallel 1/2/4 × MTP off/on), word-filled промпты с уникальным маркером, tg — open-ended
промпт (первая версия матрицы использовала «17*23 number only» — gemma4 ставила EOS после «391» и tg
измерялся над 3 токенами; исправлено в `951e5f05`). Лог прогона: `/tmp/opencode/bench_matrix2.log`.

| конфиг | pp512 | pp4096 | tg64/запрос | tg64 agg | tg128/запрос | tg128 agg |
|---|---|---|---|---|---|---|
| p1m0 | 50.2 | 50.6 | 15.7 | 10.7 | 17.2 | 16.0 |
| p1m1 | 49.3 | 50.4 | 13.4 | 10.7 | 13.7 | 12.8 |
| p2m0 | 47.4 | 50.1 | 7.7×2 | 12.8 | 8.4×2 | 15.1 |
| p2m1 | 47.9 | 50.4 | 7.3×2 | 12.8 | 8.1×2 | 15.1 |
| p4m0 | 47.4 | 50.1 | 4.3×4 | 16.0 | 4.8×4 | 18.3 |
| p4m1 | 47.9 | 50.0 | 3.0×4 | 11.6 | 3.2×4 | 12.5 |

Выводы:
- Одиночный поток не просел: p1m0 tg64 15.7 против baseline v1.9.1 14.4; pp ~50 tok/s.
- Параллельный host-путь сублинеен: aggregate tg64 10.7 → 12.8 → 16.0 (p1→p2→p4), ×4 запросов ≈ ×1.5
  throughput — мотив для R1–R4 (GPU-resident + batched `step_rows`).
- MTP на host-пути пока в минус: acceptance 69–70% на нормальном тексте (26/37, 52/75), но verify
  дорогой (4.5–8.8 с на прогон) и decode замедляется (15.7→13.4 p1; 4.3→3.0 p4). Ожидание — R3
  (resident MTP verify).
- Lossless: идентичный tg64-ответ при parallel 1/2/4 и MTP on/off (6/6 сравнений).
- Qwen4-регрессия (прод-пресет, веточный бинарник): tg64 31.5 tok/s (1 concurrent), ответ корректный.
  Одиночный путь Qwen4 параллельным рефакторингом не затронут.

## Фаза 4. MTP single-slot (путь vLLM) — портировано на v1.9.1

Реализация: `src/gemma4/mtp.rs` (отдельный загрузчик — arch `gemma4-assistant` не проходит `Gemma4Config::from_gguf`);
цикл draft→verify в `decode_greedy`; вход head'а = `concat(target_embd·√2816, hidden) → pre_projection → 1024`
(vLLM `g4_mtp.py`); `post_projection` не грузится (нужен только для multi-step drafts). Draft-внимание Q-only,
читает KV target напрямую; rope — свои параметры ассистента; без softcap. verify — слитный `step_rows_slot`
(бит-в-бит с последовательными шагами — тест `step_rows_slot_matches_sequential`); отклонённый draft убирается
из кэша `rollback_slot`. На холодном CPU fused 2-row verify может быть медленнее двух последовательных шагов
(batched matvec без weight sharing при <4 активациях) — выигрыш ожидается при n≥4 (Фаза 5) и на GPU.

- [x] 4.1 Загрузчик MTP-head из `mtp-gemma-4-26B-A4B-it-*.gguf`; KV читаются из кэша target (своих нет).
- [x] 4.2 Цикл draft→verify: k=1 (один draft на verify), accept/reject по argmax row 0, KV-откат при reject.
- [x] 4.3 Корректное SWA-окно/full-attention при verify (отклонённые позиции не остаются в KV — `rollback_slot`).
- [x] 4.4 CLI/конфиг: `--mtp`/`--mtp-model` переиспользованы; `--mtp > 1` считается за 1, `--spec-type`/`--draft-model` игнорируются с предупреждением (`own_warn`).
- [ ] 4.5 Метрики: acceptance rate — есть (`STRATA_G4_MTP_STATS=1`: drafted/accepted/%/время drafter); prometheus — не сделано.
- [x] 4.6 Проверка: на v1.9.1 порте lossless подтверждён заново — E2B local CPU serial (77–81% acceptance) и 26B ai1 serial (4/4 идентично, см. «Результаты ai1»).

## Фаза 5. MTP × parallel — реализована (lossless-проверка пройдена: `--parallel 4` с head == без head)

Реализация: единая примитивная `step_rows(rows: &[(slot, pos)], toks)` в `forward.rs` (verify-пары слота
идут подряд из его длины; `step_batch` делегирует туда и обновляет per-slot hidden); планировщик `round()`
зеркалит `decode_greedy`: фаза 1 — решение+эмиссия на каждый act (act с `ahead` эмисит gratis-токен без
forward'а), сборка rows; фаза 2 — ОДИН `step_rows` на весь батч (cross-slot batching сохранён, verify-пары
дают n≥4 на weight sharing); фаза 3 — settle per act (accept → `note_accepted` + hidden/logits row 1 +
`ahead=Some(d)`; reject → `rollback_slot` + hidden/logits row 0). `Act.ahead` + per-request stats;
`Sched<'a,'b>` держит `MtpDrafter<'b>`; `sched::run`/`serve_par` принимают `aux: Option<Gguf>`; main.rs
передаёт head в parallel-ветку (прежнее warn-and-ignore удалено). Draft depth = 1 (один draft на verify);
multi-step drafts — отдельная будущая фича.

- [x] 5.1 Отдельный `draft_state` в `SlotState` не понадобился: drafter читает KV target напрямую (Q-only внимание).
- [x] 5.2 Верификация с фиксированным k=1: draft на каждый слот → verify-пары в общем батче → per-slot accept/reject.
- [ ] 5.3 Адаптивность (позже): уменьшать/выключать k при заполненных слотах (смысл Dynamic Speculative Decoding).
- [x] 5.4 Критерий включения: acceptance 50–71% (локальный CPU-прогон); на 26B/MI50 serial acceptance 50–100%, drafter 12–88 ms/draft. Полная бенч-матрица throughput — Фаза 6.

## Фаза 6. Бенчи, доки, rollout

- [ ] 6.1 Бенч-матрица: 26B MoE при `parallel=1/2/4` (pp 512/4096, tg 64/128), MTP off/k=1/k=2; smoke 31B dense (fit=1 слот).
- [ ] 6.2 Регрессия Qwen4: контрольный `qwen4_191_base`.
- [ ] 6.3 `docs/MODELS.md`: убрать `--parallel/--kv/--chunk` из «no effect» для gemma4; README/port notes.
- [ ] 6.4 Отдельный коммит с результатами до/после (образец `docs/BENCH-20261228.md` в port-репо).
- [ ] 6.5 Rollout: prod без изменений до тестов; пакеты в `/root/packages/`.

## Зависимости

```
Фаза 0 ──┬──> Фаза 4 (MTP) ──────────┐
Фаза 1 ──> 2 ──> 3 (планировщик) ────┼──> 5 (MTP×parallel) ──> 6 (benches/rollout)
```

## Риски

| Риск | Митигация |
|---|---|
| Формат MTP-GGUF не ложится на загрузчик | Фаза 0 до кода; при несовпадении отдельный парсер |
| Память KV: 31B dense почти 1 слот | Ring-buffer SWA (1.3), честный fit-лог |
| CPU-attention узкое место при 4 слотах | rayon по (slot,head); matvec-выигрыш батча окупается |
| Битовая несовместимость вывода | Тесты 1.4/2.5/4.6; `parallel=1` == baseline |
| MoE-батч убьёт локальность экспертов | Группировка по экспертам (2.3) |
| Правки общих `main.rs`/`serve.rs` заденут Qwen4 | Контрольный `qwen4_191_base` (6.2) |

Оценка: ~13–19 рабочих дней (MVP без Фазы 5: ~10–15).
