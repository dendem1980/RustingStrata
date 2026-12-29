# Gemma 4 MTP (assistant) — формат и семантика (Фаза 0)

Аудит GGUF-артефактов и эталонной реализации (vLLM `gemma4_mtp.py`, Apache-2.0) для 26B-A4B.
Файлы: `mtp-gemma-4-26B-A4B-it.gguf` (Q4_0, 252 MB), `-Q8_0` (462 MB), `-F16` (855 MB);
target: `gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf` (14.2 GB).

## Target `gemma4` (сверка)

30 слоёв, n_embd 2816, dense ffn 2112 + 128 экспертов (top-8, ffn_exp 704), 16 голов внимания,
`head_count_kv = [8,8,8,8,8,2] × 5` (каждый 6-й слой — full-attention с 2 KV-головами),
key/value_length 512 (full) / 256 (swa), sliding_window 1024,
`sliding_window_pattern` = full на слоях 5,11,17,23,29, rope base 1e6 (full) / 1e4 (swa),
ctx_train 262144, vocab 262144, softcap 30, `shared_kv_layers = 0`.
Полные слои не имеют `attn_v` (V = K до.norm — уже учтено в RS `forward.rs`).

## Assistant `gemma4-assistant`

Мета: 4 слоя (`nextn_predict_layers = 4`), hidden 1024, backbone hidden 2816
(`embedding_length_out`), dense ffn 8192 (без экспертов), 16 голов,
`head_count_kv = [8,8,8,2]`, key/value 512 (full) / 256 (swa), window 1024,
pattern `[sliding, sliding, sliding, full]`, rope base 1e6/1e4, ctx 131072,
vocab 262144, тот же токенизатор, `shared_kv_layers = 4`.

Тензоры (49): `token_embd [1024, 262144]` (draft-размерность, tied lm_head),
`rope_freqs [256]`, `output_norm [1024]`,
`nextn.pre_projection [5632, 1024]`, `nextn.post_projection [1024, 2816]`,
на слой `blk.{0..3}`: `attn_norm`, `layer_output_scale [1]`, `ffn_{gate,up,down}` (8192),
`post_attention_norm`, `post_ffw_norm`, `ffn_norm`, `attn_output`, `attn_q`, `attn_q_norm`.
- sliding-слои (0–2): `attn_q [1024, 4096]` = 16×256, `attn_q_norm [256]`, `attn_output [4096, 1024]`.
- full-слой (3): `attn_q [1024, 8192]` = 16×512, `attn_q_norm [512]`, `attn_output [8192, 1024]`.

**КЛЮЧЕВОЕ: у ассистента нет `attn_k`/`attn_v`/`attn_k_norm` — внимание Q-only.**
K/V читаются из KV-кэша target-модели во время выполнения (vLLM: "shares KV cache with the target").
Следствие для RS: ассистенту не нужен собственный KV-кэш вообще — ни в Фазе 4, ни в Фазе 5
(per-slot стоимость draft-состояния пренебрежимо мала: только `backbone_hidden` 2816×f32 на слот).

## Карта KV-sharing (vLLM `_kv_sharing_target_layer_names`)

Каждый MTP-слой читает K/V из **последнего** target-слоя того же типа внимания, владеющего KV:
- MTP-слои 0–2 (sliding) → target-слой **28** (последний sliding; 8 KV-голов × 256, GQA rep 16/8 = 2);
- MTP-слой 3 (full) → target-слой **29** (последний full; 2 KV-головы × 512, rep 16/2 = 8).

`head_count_kv = [8,8,8,2]` ассистента точно совпадает с target-слоями 28/28/28/29 — карта подтверждена метаданными.
В RS KV target-слоя — это `cache[il].k/.v` (плоские f32-буферы `[pos * nkv * hd]`), т.е. ассистент может читать их напрямую.

## Семантика draft-шага (vLLM `Gemma4MultiTokenPredictor.forward`)

1. Вход: токен эмбедится **эмбеддингами target** (backbone-размерность 2816, умножить на
   normalizer `sqrt(2816)` — конвенция target) и конкатенируется с `hidden_states` (2816):
   `concat(2816 + 2816 = 5632) → pre_projection → 1024`.
2. 4 decoder-слоя (pre-norm → Q-only attention с rope на текущей позиции target, скользящее окно
   по типу слоя, q_norm на голову → o_proj → post_attention_layernorm → pre_ffn norm + residual →
   GLU MLP (gate/up/down 8192) → post_ffw norm → +residual → × `layer_output_scale`).
3. `draft_hidden = output_norm(hidden)`; логиты — через lm_head размерности 1024
   (tied к `token_embd` ассистента); softcap — из конфига draft (в GGUF ассистента не найден,
   у target 30 — уточнить при реализации).
4. `backbone_hidden_next = post_projection(draft_hidden)` (2816) — фидбек в следующий draft-шаг.
5. Верификация target-моделью: один forward на k+1 позиций; принятый префикс двигает KV target;
   `hidden_states` для следующего draft-итерации — hidden target-модели на позиции последнего
   принятого токена (выход последнего decoder-слоя, residual до `output_norm` — уточнить по
   пропозеру vLLM при реализации).
6. Позиции draft-токенов = позиции target (обычный RoPE, не M-RoPE); sliding-окно 1024 применяется
   к чтению KV.

Вход `masked_embedding`/centroids (HierarchicalLMHead) в наших GGUF отсутствует — не реализуем.

## Решения Фазы 0

- **0.4: отдельный загрузчик `Gemma4Mtp`** (архитектура `gemma4-assistant` отличается от `gemma4`:
  Q-only внимание, свои проекции, нет экспертов; переиспользовать каркас `--mtp`/`--mtp-model` в
  `main.rs`/`config.rs` на уровне CLI/конфига, но forward — отдельный модуль `src/gemma4/mtp.rs`).
- Арх-check в `Gemma4Config::from_gguf` (`ensure!(arch == "gemma4")`) ассистент не пропустит —
  свой парсер конфига для `gemma4-assistant`.
- KV target-модели в RS — f32 на CPU; чтение из него draft-вниманием тривиально и не требует
  переноса на GPU (внимание gemma4 и так CPU).
- `STRATA_G4_*` переменные и `gpu_defaults()` переиспользовать.

## Открытые вопросы (закрыть в Фазе 4)

1. Точный тензор `hidden_states`, который target провайдит пропозеру (residual после последнего
   слоя до `output_norm`?) — сверить по коду пропозера vLLM.
2. Softcap логитов ассистента (есть/нет в HF-конфиге чекпойнта).
3. Normalizer `sqrt(2816)` для входных эмбеддингов — применить и проверить lossless-сверку с target.
4. Поведение при отклонении draft-токенов: откат positions/KV — у target-движка RS prefill уже инкрементальный,
   verify = prefill на k+1 токенов с последующим откатом при reject.
