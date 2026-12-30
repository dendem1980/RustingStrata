# План: GPU-resident gemma4 — slot-aware KV и батчевый resident decode

Ветка: `gemma4-parallel`. Цель: resident GPU-путь (`STRATA_G4_RESIDENT=1`, `src/gemma4/forward/gpu.rs` +
`gpu_prefill.rs`) поддерживает `--parallel N` и MTP, чтобы 26B на MI50 не падал в host fallback при
многослотовом serve. Сейчас resident — single-slot (`forward.rs:616` assert), MTP resident не поддержан.

## Референс: Qwen4 resident уже делает то же самое

`gpu_model.rs` (~5940–6060) — батчевый resident decode на N строк с per-slot KV:

- `rows: Vec<(slot, pos)>` — активные строки батча, каждая со своим слотом и позицией;
- веса: `gemvq(w, x, x_stride, xq, y, y_stride, nt)` — один проход по весу на все строки (квантованные и нет);
- KV: per-row `kv_store(k_r, v_r, kc[sl], vc[sl], kv, 1, step + 8*r, hd)` — запись в кэш своего слота
  (строка 5976–5982); single-slot вариант — `kv_store(..., nt, step, hd)` одним вызовом (6031);
- attention: per-row `attn_decode_q(q_r, kc[sl], vc[sl], ..., nt=1)` (6001–6005) либо батчем по слоту
  при `kv_only`/fused-ветке; `g.batch(&mut ...)` группирует вызовы в одну submission;
- MoE: `gemvq(down, ge, ..., nt)` по expert-строкам; mailbox CPU-воркера меряется строками.

Backend-примитивы, необходимые gemma4, уже есть в `backend.rs`: `gemvq`/`gemvn` (nt, stride),
`gemv_rows_n` (embedding lookup строк), `rms_norm` (rows), `rope_pairs`/`rope_neox` (rows + step buf),
`kv_store` (t + step), `attn_decode_q` (nt, gq_min, sel/win/sink). Новых Vulkan/CUDA-кернелов не нужно.

## Что сейчас в `GpuG4` (single-slot)

- На слой: один `kc`/`vc` (`Buf`, rows = `ctx` для full-attention, `swa_cap` ring для SWA-слоёв);
  один счётчик `drop`, один `step`-буфер `(pos, seq)`, `compact_swa` по ring'у.
- `step(m, x, pos, want)`: один токен — цепочка `gemv` по слоям, logits readback.
- Prefill: `gpu_prefill.rs`, чанками `STRATA_G4_CHUNK=256`, scratch `Pf`.
- Ограничения on open: `n_embd_pl == 0 && kv_from == n_layer` (E-модели не поддерживаются — 26B-A4B проходит),
  `n_used <= 32`, cvec → off.

## Фазы

### R1. Per-slot KV и состояние (без батча) — корректность

- `GLayer { kc, vc }` → `kcs/vcs: Vec<Buf>` (по числу слотов); `drop: Vec<usize>`, `pos: Vec<usize>` в `GpuG4`.
- `step` получает слот: `step_slot(m, slot, x, pos, want)`; `compact_swa(slot, ...)`; `p0 == 0` сбрасывает
  drop слота. Контракт с host-путём: `reset_slot(slot)` обнуляет pos/drop слота.
- `forward.rs`: снять assert single-slot; `step_slot` → `gpu.step_slot`, `prefill_slot` → resident prefill
  в кэш слота (chunk-цикл уже пишет в `kc` — параметризовать буфером слота).
- VRAM: KV × parallel; логировать в `say!` при open. Для 26B (n_kv GQA, ctx 8192) — сотни MB на слот,
  бюджет есть; при нехватке — fallback на host path (как cvec).
- Проверка: `parallel=1` resident бит-в-бит == текущий resident; `parallel=2..4` по слотам == host path
  (тест `step_batch_matches_slot_by_slot` в resident-режиме, `STRATA_G4_RESIDENT=1` в CI-юните с GPU нет —
  только ручной прогон на ai1 + локальный VEGA20 если есть).

### R2. Батчевый resident decode `step_rows`

- Новый `GpuG4::step_rows(&mut self, rows: &[(slot, pos)], toks, want) -> Vec<Option<Vec<f32>>>` по образцу
  Qwen4: веса `gemvq(nt)`, rms_norm/rope rows, per-row `kv_store`/`attn_decode_q` в кэш своего слота
  (внутри `be.batch`), embedding `gemv_rows_n`.
- `forward.rs::step_rows`/`step_batch`: если `gpu.is_some()` → резидентный путь вместо host (сейчас assert
  «does not support batched rows», forward.rs:699/746).
- MoE: expert-строки батча через уже существующий `ExpertCache`/mailbox (`CpuWorker::with(be, k, n, ...)`
  уже merяет строки — проверить `nt` > k, при необходимости несколько begin/wait-циклов на слой).
- Проверка: lossless vs host path на E2B/26B; acceptance MTP == host.

### R3. Resident MTP verify

- Verify-пары (slot, pos), (slot, pos+1) — обычное `step_rows`: draft-токены и verify идут строками батча;
  откат — per-slot `pos -= rejected` (в резиденте KV-строки перезаписываются при следующем step, rollback =
  только откат позиции, как в host `rollback_slot`).
- Drafter (MtpDrafter) остаётся host (4 слоя, Q-only) или переносится позже; сначала — verify на карте.

### R4. Авто-fit и интеграция в serve_par

- При open считать: free VRAM − weights − expert slots − scratch → максимум слотов KV при `--ctx`;
  `--parallel N` с N > fit → warn + reduce (или host path, по выбору).
- `serve_par`/`Runner::OwnPar`: resident-ветка gemma4; `STRATA_G4_RESIDENT` остаётся env-опцией, prod не трогать.
- Бенчи: parallel 1/2/4 × MTP off/on resident vs host (продолжение Фазы 6, `docs/PLAN-GEMMA4.md`).

## Риски

| Риск | Митигация |
|---|---|
| Per-row `attn_decode_q` (nt=1 × N строк) медленнее одного батч-вызова | Группировать строки одного слота; при N≤4 overhead мал (Qwen4 так и делает) |
| VRAM: KV ×4 слота + expert slots | Auto-fit R4; `--vram-margin`; fallback host |
| Resident+MTP rollback (позиции SWA ring) | R3 после R2 lossless; тесты == host acceptance |
| Лава кода в `gpu.rs` (уже 1000+ строк) | Ревью-коммиты по фазам; `gpu_rows.rs` отдельным `#[path]`-модулем при росте |

## Статус

- [x] R1 per-slot KV — готов (2026-12-30): per-slot `kc/vc: Vec<Buf>`, per-slot `drop`, `ensure_slots` (дорастка при
  `add_slot`), slot-параметры в `step`/`prefill`/`compact_swa_parts`; forward.rs single-slot asserts сняты;
  `STRATA_G4_MARGIN` (MiB) override для малых карт. Проверка: CPU 14/14 (`STRATA_G4_CPU=1`), VEGA20 8 layers
  (`STRATA_G4_TEST_LAYERS=8`): logits-match-host ok + новый `resident_multi_slot_isolation` ok
  (slot0 cos 0.992, slot1 cos 0.991; «K/V cache grown to 2 slots»)
- [ ] R2 batched decode — не начата
- [ ] R3 MTP verify — не начата
- [ ] R4 auto-fit/serve_par — не начата
- [x] Референс-аудит Qwen4 resident (этот документ, 2026-12-30)