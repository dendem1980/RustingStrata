//! The MTP drafter of gemma4: the `gemma4-assistant` head (one `nextn` block) proposes the token after `next`
//! from the target's post-final-norm hidden, and the target verifies it in one fused pass (`step_rows_slot`).
//! Mirrors vLLM's `Gemma4MTPModel` (`gemma4_mtp.py`): the drafter has no KV of its own — its query-only
//! attention reads the target's cache at the last target layer of the same window type, and its scores carry
//! no `1/sqrt(hd)` scaling (the target's queries are per-head RMS-normed, the head trains with scaling 1.0).
use super::forward::{rope_by, rope_table, gelu, Gemma4Model};
use super::Gemma4Config;
use crate::deepseek::mat::{Mat, vec_f32};
use crate::deepseek::ops::rms_norm_w;
use crate::gguf::Gguf;
use anyhow::{Context, Result, ensure};
use std::sync::atomic::{AtomicU64, Ordering};

/// The `gemma4-assistant` config. Its own parser: the assistant metadata carries `shared_kv_layers` and the
/// target's per-layer-input keys, which `Gemma4Config::from_gguf` rejects for a target — here they are noise.
struct MtpConfig {
    n_layer: usize,
    n_embd: usize,
    n_head: usize,
    n_ff: usize,
    eps: f32,
    window: usize,
    /// per layer: sliding-window layer?
    swa: Vec<bool>,
    hd_swa: usize,
    hd_full: usize,
    base_swa: f32,
    base_full: f32,
    /// the target's embedding width the drafter's input concat expects
    embd_out: usize,
}

impl MtpConfig {
    fn from_gguf(g: &Gguf) -> Result<MtpConfig> {
        let arch = g.get("general.architecture")?.as_str().unwrap_or("");
        ensure!(arch == "gemma4-assistant", "architecture '{arch}' is not gemma4-assistant");
        let k = |s: &str| format!("gemma4-assistant.{s}");
        let u = |s: &str| -> Result<usize> { Ok(g.get(&k(s))?.as_u64().with_context(|| k(s))? as usize) };
        let f = |s: &str| -> Result<f32> { g.get(&k(s))?.as_f32().with_context(|| k(s)) };
        let arr = |s: &str| -> Result<Vec<usize>> {
            g.get(&k(s))?.as_arr().with_context(|| k(s))?.iter().map(|v| v.as_u64().map(|x| x as usize).with_context(|| k(s))).collect()
        };
        let n_layer = u("block_count")?;
        let swa: Vec<bool> = arr("attention.sliding_window_pattern")?.into_iter().map(|b| b != 0).collect();
        ensure!(swa.len() == n_layer, "sliding_window_pattern does not match block_count");
        Ok(MtpConfig {
            n_layer,
            n_embd: u("embedding_length")?,
            n_head: u("attention.head_count")?,
            n_ff: u("feed_forward_length")?,
            eps: f("attention.layer_norm_rms_epsilon")?,
            window: u("attention.sliding_window")?,
            swa,
            hd_swa: u("attention.key_length_swa")?,
            hd_full: u("attention.key_length")?,
            base_swa: f("rope.freq_base_swa")?,
            base_full: f("rope.freq_base")?,
            embd_out: u("embedding_length_out")?,
        })
    }
    fn hd(&self, il: usize) -> usize { if self.swa[il] { self.hd_swa } else { self.hd_full } }
}

struct DLayer<'a> {
    attn_norm: Vec<f32>,
    wq: Mat<'a>,
    wo: Mat<'a>,
    q_norm: Vec<f32>,
    post_attn_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    gate: Mat<'a>,
    up: Mat<'a>,
    down: Mat<'a>,
    post_ffw_norm: Vec<f32>,
    out_scale: f32,
}

/// The draft head. Weights are immutable, so `propose` takes `&self`; the acceptance counters are atomic and
/// serve the stats (`STRATA_G4_MTP_STATS=1`). `post_projection` is deliberately not loaded: it feeds the
/// drafter its own hidden for multi-step drafts (not yet — one draft per verify, single slot or batched);
/// one draft per verify needs it nowhere.
pub struct MtpDrafter<'a> {
    cfg: MtpConfig,
    lm_head: Mat<'a>,
    pre: Mat<'a>,
    out_norm: Vec<f32>,
    rope_freqs: Vec<f32>,
    layers: Vec<DLayer<'a>>,
    /// the target layer each assistant layer reads its KV from (the last target layer of the same window type)
    kv_src: Vec<usize>,
    /// the target KV head count of those layers
    t_nkv: Vec<usize>,
    /// the target K/V owner layers the drafter reads, ascending and unique — the host K/V mirror of a resident
    /// decode mirrors exactly these (`Gemma4Model::enable_kv_mirror`)
    mirror_srcs: Vec<usize>,
    n_vocab: usize,
    drafted: AtomicU64,
    accepted: AtomicU64,
}

impl<'a> MtpDrafter<'a> {
    pub fn new(aux: &'a Gguf, tc: &Gemma4Config) -> Result<MtpDrafter<'a>> {
        let cfg = MtpConfig::from_gguf(aux)?;
        ensure!(cfg.embd_out == tc.n_embd, "assistant expects target embd {} but the target has {}", cfg.embd_out, tc.n_embd);
        let m = |n: &str| Mat::load(aux, n);
        let v = |n: &str| vec_f32(aux, n);
        let emb = aux.tensors.get("token_embd.weight").context("assistant: missing token_embd.weight")?;
        // the assistant's tied lm_head: [n_embd, vocab] over the target's vocabulary
        let n_vocab = emb.dims[1] as usize;
        ensure!(emb.dims[0] as usize == cfg.n_embd && n_vocab == tc.n_vocab, "assistant lm_head {:?} does not fit the target", emb.dims);
        let pre = m("nextn.pre_projection.weight")?;
        ensure!(pre.cols == 2 * tc.n_embd && pre.rows == cfg.n_embd,
            "assistant pre_projection is not [{}, {}]: {}x{}", 2 * tc.n_embd, cfg.n_embd, pre.cols, pre.rows);
        let mut layers = vec![];
        let (mut kv_src, mut t_nkv, mut srcs) = (vec![], vec![], vec![]);
        for il in 0..cfg.n_layer {
            // the KV source: the LAST target layer of the same window type (vLLM `_kv_sharing_target_layer_names`)
            let lt = tc.swa.iter().rposition(|&s| s == cfg.swa[il]).with_context(|| format!("no target layer of window type {}", cfg.swa[il]))?;
            // A shared-KV target layer keeps its K/V in the cache of the layer it resolves to.
            let src = tc.kv_src(lt);
            srcs.push(src);
            ensure!(tc.hd(lt) == cfg.hd(il), "assistant layer {il} head dim {} != target layer {lt} {}", cfg.hd(il), tc.hd(lt));
            ensure!(cfg.n_head % tc.n_kv[src] == 0, "assistant head_count {} does not divide target layer {lt} n_kv {}", cfg.n_head, tc.n_kv[src]);
            let l = DLayer {
                attn_norm: v(&format!("blk.{il}.attn_norm.weight"))?,
                wq: m(&format!("blk.{il}.attn_q.weight"))?,
                wo: m(&format!("blk.{il}.attn_output.weight"))?,
                q_norm: v(&format!("blk.{il}.attn_q_norm.weight"))?,
                post_attn_norm: v(&format!("blk.{il}.post_attention_norm.weight"))?,
                ffn_norm: v(&format!("blk.{il}.ffn_norm.weight"))?,
                gate: m(&format!("blk.{il}.ffn_gate.weight"))?,
                up: m(&format!("blk.{il}.ffn_up.weight"))?,
                down: m(&format!("blk.{il}.ffn_down.weight"))?,
                post_ffw_norm: v(&format!("blk.{il}.post_ffw_norm.weight"))?,
                out_scale: v(&format!("blk.{il}.layer_output_scale.weight"))?[0],
            };
            let qw = cfg.n_head * cfg.hd(il);
            ensure!(l.wq.cols == cfg.n_embd && l.wq.rows == qw, "assistant layer {il} attn_q is not [{}, {}]: {}x{}", cfg.n_embd, qw, l.wq.cols, l.wq.rows);
            layers.push(l);
            kv_src.push(lt);
            t_nkv.push(tc.n_kv[src]);
        }
        srcs.sort_unstable();
        srcs.dedup();
        Ok(MtpDrafter {
            lm_head: Mat::load(aux, "token_embd.weight")?,
            pre,
            out_norm: v("output_norm.weight")?,
            rope_freqs: v("rope_freqs.weight")?,
            layers,
            kv_src,
            t_nkv,
            mirror_srcs: srcs,
            n_vocab,
            cfg,
            drafted: AtomicU64::new(0),
            accepted: AtomicU64::new(0),
        })
    }

    pub fn drafted(&self) -> u64 { self.drafted.load(Ordering::Relaxed) }
    pub fn accepted(&self) -> u64 { self.accepted.load(Ordering::Relaxed) }
    pub fn note_accepted(&self) { self.accepted.fetch_add(1, Ordering::Relaxed); }

    /// The target K/V owner layers the drafter reads (ascending, unique): a resident decode mirrors exactly
    /// these into the host K/V cache the drafter reads.
    pub fn kv_mirror_layers(&self) -> &[usize] { &self.mirror_srcs }

    /// The greedy token after `next`, from the slot's current hidden (the state of the position `next` sits at
    /// minus one — the one that produced the target's present logits). Call `step_rows_slot([next, d])` to
    /// verify it; `drafted` counts every proposal.
    pub fn propose(&self, m: &Gemma4Model, slot: usize, next: u32) -> u32 {
        let cfg = &self.cfg;
        // the query position: the hidden's — the cache ends there, and the draft attends over rows up to it
        let pos = m.toks(slot).len() - 1;
        // [emb(next) ; hidden] -> pre_projection (RS `embed` already carries the sqrt(n_embd) factor)
        let mut inp = Vec::with_capacity(2 * cfg.embd_out);
        inp.extend_from_slice(&m.embed(next));
        inp.extend_from_slice(m.slot_hidden(slot));
        let mut x = vec![0f32; cfg.n_embd];
        self.pre.matvec(&inp, &mut x);
        for il in 0..cfg.n_layer {
            let (l, swa) = (&self.layers[il], cfg.swa[il]);
            let (hd, qw) = (cfg.hd(il), cfg.n_head * cfg.hd(il));
            let (base, factors) = if swa { (cfg.base_swa, None) } else { (cfg.base_full, Some(&self.rope_freqs[..])) };
            let mut nrm = vec![0f32; cfg.n_embd];
            rms_norm_w(&x, &l.attn_norm, cfg.eps, &mut nrm);
            let mut q = vec![0f32; qw];
            l.wq.matvec(&nrm, &mut q);
            // per head: weighted RMS norm, then rope at the hidden's position (the assistant's own rope params)
            let table = rope_table(pos, hd, base, factors);
            for h in q.chunks_mut(hd) {
                let mut t = vec![0f32; hd];
                rms_norm_w(h, &l.q_norm, cfg.eps, &mut t);
                h.copy_from_slice(&t);
                rope_by(h, &table);
            }
            // Q-only attention over the target's KV: a query head `j` reads KV head `j / rep` (as in `attn_batch`),
            // the scores carry no scaling (vLLM `self.scaling = 1.0`), the softmax as in the target's attention
            let (ck, cv, s0) = m.kv(slot, self.kv_src[il]);
            let (nkv, rep) = (self.t_nkv[il], cfg.n_head / self.t_nkv[il]);
            let lo = if swa { (pos + 1).saturating_sub(cfg.window).max(s0) } else { s0 };
            let np = pos + 1 - lo;
            let mut o = vec![0f32; qw];
            for kvh in 0..nkv {
                for r in 0..rep {
                    let off = (kvh * rep + r) * hd;
                    let mut sc = vec![0f32; np];
                    for i in 0..np {
                        let kr = &ck[((lo + i - s0) * nkv + kvh) * hd..];
                        sc[i] = crate::weights::dot(&q[off..off + hd], kr);
                    }
                    let mx = sc.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                    let mut sum = 0f32;
                    for s in sc.iter_mut() { *s = (*s - mx).exp(); sum += *s; }
                    for s in sc.iter_mut() { *s /= sum; }
                    for i in 0..np {
                        let vr = &cv[((lo + i - s0) * nkv + kvh) * hd..];
                        let oh = &mut o[off..off + hd];
                        for (o, v) in oh.iter_mut().zip(vr) { *o += sc[i] * v; }
                    }
                }
            }
            let mut a = vec![0f32; cfg.n_embd];
            l.wo.matvec(&o, &mut a);
            let mut an = vec![0f32; cfg.n_embd];
            rms_norm_w(&a, &l.post_attn_norm, cfg.eps, &mut an);
            an.iter_mut().zip(&x).for_each(|(a, x)| *a += x);
            // the dense FFN (the assistant has no experts), then the post-FFW norm and the scaled residual
            let mut nff = vec![0f32; cfg.n_embd];
            rms_norm_w(&an, &l.ffn_norm, cfg.eps, &mut nff);
            let (mut g, mut u) = (vec![0f32; cfg.n_ff], vec![0f32; cfg.n_ff]);
            l.gate.matvec(&nff, &mut g);
            l.up.matvec(&nff, &mut u);
            for j in 0..cfg.n_ff { g[j] = gelu(g[j]) * u[j]; }
            let mut mlp = vec![0f32; cfg.n_embd];
            l.down.matvec(&g, &mut mlp);
            let mut h = vec![0f32; cfg.n_embd];
            rms_norm_w(&mlp, &l.post_ffw_norm, cfg.eps, &mut h);
            h.iter_mut().zip(&an).for_each(|(h, a)| *h += a);
            let os = l.out_scale;
            h.iter_mut().for_each(|v| *v *= os);
            x = h;
        }
        // no softcap on the draft logits: the accept decision reads the target's logits, and softcap is monotone
        let mut nrm = vec![0f32; cfg.n_embd];
        rms_norm_w(&x, &self.out_norm, cfg.eps, &mut nrm);
        let mut logits = vec![0f32; self.n_vocab];
        self.lm_head.matvec(&nrm, &mut logits);
        let d = logits.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).unwrap().0 as u32;
        self.drafted.fetch_add(1, Ordering::Relaxed);
        d
    }
}