//! Single-token CPU reference forward for Gemma 4 (26B-A4B, dense, and the E models with per-layer embeddings and
//! shared-KV layers; mirrors llama.cpp gemma4.cpp). Matvecs use the GPU when enabled.
use super::Gemma4Config;
use crate::deepseek::mat::{Mat, matvec_many, matvec_rows, matvec_rows_many, matvec_rows_sets, vec_f32};
use crate::deepseek::ops::{rms_norm, rms_norm_w};
use crate::gguf::Gguf;
use anyhow::{Result, ensure};
use rayon::prelude::*;

mod gpu;

struct Layer<'a> {
    attn_norm: Vec<f32>,
    wq: Mat<'a>,
    /// none on a shared-KV layer
    wk: Option<Mat<'a>>,
    /// full-attention layers have no V projection: V = K before its norm
    wv: Option<Mat<'a>>,
    wo: Mat<'a>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    /// per-layer embedding block (E models): input gate, projection, post norm
    ple: Option<(Mat<'a>, Mat<'a>, Vec<f32>)>,
    post_attn_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    gate: Mat<'a>,
    up: Mat<'a>,
    down: Mat<'a>,
    post_ffw_norm: Vec<f32>,
    post_ffw_norm_1: Option<Vec<f32>>,
    pre_ffw_norm_2: Option<Vec<f32>>,
    post_ffw_norm_2: Option<Vec<f32>>,
    router: Option<Mat<'a>>,
    router_scale: Option<Vec<f32>>,
    gate_up: Option<Mat<'a>>,
    down_exps: Option<Mat<'a>>,
    down_scale: Option<Vec<f32>>,
    out_scale: f32,
}

/// The per-layer embeddings of the E models: a token table with a slice a layer, and a projection of the input row.
struct Ple<'a> {
    embd: Mat<'a>,
    proj: Mat<'a>,
    norm: Vec<f32>,
}

#[derive(Default)]
struct Cache {
    k: Vec<f32>,
    v: Vec<f32>,
    /// first position kept in `k`/`v` (sliding-window layers drop older rows; full-attention layers keep 0)
    start: usize,
}

/// The state of one request (one slot): its token history and per-layer KV cache. The weights are shared
/// by all slots; only this is per request. Slot 0 keeps the behaviour of the single-request model.
pub struct SlotState {
    pub toks: Vec<u32>,
    cache: Vec<Cache>,
    /// the post-final-norm hidden of the position that produced the current logits (the MTP drafter's input);
    /// empty until the first step with the head on
    hidden: Vec<f32>,
}

pub struct Gemma4Model<'a> {
    pub cfg: Gemma4Config,
    tok_embd: Mat<'a>,
    out_norm: Vec<f32>,
    /// proportional-rope frequency factors of the full-attention layers
    rope_freqs: Vec<f32>,
    ple: Option<Ple<'a>>,
    layers: Vec<Layer<'a>>,
    /// one entry per serving slot (slot 0 is the single-request model)
    slots: Vec<SlotState>,
    pub trace: bool,
    #[cfg(feature = "cvec")]
    cvec: Option<crate::cvec::CvecHost>,
    #[cfg(feature = "cvec")]
    cvec_on: bool,
    #[cfg(feature = "cvec")]
    cvec_kv_on: bool,
    /// `STRATA_G4_RESIDENT`: the layers run on the card (see `gpu`).
    gpu: Option<gpu::GpuG4>,
}

pub(super) fn gelu(x: f32) -> f32 {
    0.5 * x * (1.0 + (0.797_884_6 * x * (1.0 + 0.044715 * x * x)).tanh())
}

/// First position a sliding-window layer must keep after its cache was last written up to `end`
/// (exclusive): a token at any position `q >= end` reads from `q + 1 - window`, never below this.
fn swa_keep_from(end: usize, window: usize) -> usize {
    end.saturating_add(1).saturating_sub(window)
}

/// NEOX rope on one head: pairs (i, i + n_rot/2), theta = pos * base^(-2i/n_rot) / factor[i].
/// (sin, cos) of each pair's angle at `pos`: one table serves every head of a token.
pub(super) fn rope_table(pos: usize, n_rot: usize, base: f32, factors: Option<&[f32]>) -> Vec<(f32, f32)> {
    (0..n_rot / 2).map(|i| {
        let mut theta = pos as f32 * base.powf(-2.0 * i as f32 / n_rot as f32);
        if let Some(f) = factors { theta /= f[i]; }
        theta.sin_cos()
    }).collect()
}

/// `m` times each of the `nt` rows of `x`: decode's matvec for one row.
fn mv(m: &Mat, x: &[f32], nt: usize) -> Vec<f32> {
    if nt > 1 { return matvec_rows(m, &x.chunks_exact(m.cols).collect::<Vec<_>>()); }
    let mut y = vec![0f32; m.rows];
    m.matvec(x, &mut y);
    y
}

pub(super) fn rope_by(x: &mut [f32], table: &[(f32, f32)]) {
    let h = table.len();
    for (i, &(s, c)) in table.iter().enumerate() {
        let (a, b) = (x[i], x[i + h]);
        x[i] = a * c - b * s;
        x[i + h] = a * s + b * c;
    }
}

pub static PROF: [std::sync::atomic::AtomicU64; 12] = [const { std::sync::atomic::AtomicU64::new(0) }; 12];
fn lap(i: usize, t: &mut std::time::Instant) { PROF[i].fetch_add(t.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed); *t = std::time::Instant::now(); }

impl<'a> Gemma4Model<'a> {
    pub fn new(g: &'a Gguf) -> Result<Self> { Self::new_par(g, 1) }

    /// The model with `slots` slots reserved up front (`--parallel`): the resident K/V is sized for all of them at
    /// load, before the expert pool, and the load fails with a clear error when they do not fit (P1).
    pub fn new_par(g: &'a Gguf, slots: usize) -> Result<Self> {
        let cfg = Gemma4Config::from_gguf(g)?;
        let mut layers = vec![];
        for il in 0..cfg.n_layer {
            let m = |n: &str| Mat::load(g, &format!("blk.{il}.{n}"));
            let v = |n: &str| vec_f32(g, &format!("blk.{il}.{n}"));
            let om = |n: &str| -> Result<Option<Mat<'a>>> { Ok(if g.tensors.contains_key(&format!("blk.{il}.{n}")) { Some(m(n)?) } else { None }) };
            let ov = |n: &str| -> Result<Option<Vec<f32>>> { Ok(if g.tensors.contains_key(&format!("blk.{il}.{n}")) { Some(v(n)?) } else { None }) };
            anyhow::ensure!(il >= cfg.kv_from || g.tensors.contains_key(&format!("blk.{il}.attn_k.weight")), "layer {il} has no attn_k");
            layers.push(Layer {
                attn_norm: v("attn_norm.weight")?,
                wq: m("attn_q.weight")?,
                wk: om("attn_k.weight")?,
                wv: if g.tensors.contains_key(&format!("blk.{il}.attn_v.weight")) { Some(m("attn_v.weight")?) } else { None },
                wo: m("attn_output.weight")?,
                q_norm: v("attn_q_norm.weight")?,
                k_norm: if il < cfg.kv_from { v("attn_k_norm.weight")? } else { vec![] },
                ple: if cfg.n_embd_pl > 0 { Some((m("inp_gate.weight")?, m("proj.weight")?, v("post_norm.weight")?)) } else { None },
                post_attn_norm: v("post_attention_norm.weight")?,
                ffn_norm: v("ffn_norm.weight")?,
                gate: m("ffn_gate.weight")?,
                up: m("ffn_up.weight")?,
                down: m("ffn_down.weight")?,
                post_ffw_norm: v("post_ffw_norm.weight")?,
                post_ffw_norm_1: ov("post_ffw_norm_1.weight")?,
                pre_ffw_norm_2: ov("pre_ffw_norm_2.weight")?,
                post_ffw_norm_2: ov("post_ffw_norm_2.weight")?,
                router: om("ffn_gate_inp.weight")?,
                router_scale: ov("ffn_gate_inp.scale")?,
                gate_up: om("ffn_gate_up_exps.weight")?,
                down_exps: om("ffn_down_exps.weight")?,
                down_scale: ov("ffn_down_exps.scale")?,
                out_scale: v("layer_output_scale.weight")?[0],
            });
        }
        let n = cfg.n_layer;
        let mut model = Gemma4Model {
            gpu: None,
            tok_embd: Mat::load(g, "token_embd.weight")?,
            out_norm: vec_f32(g, "output_norm.weight")?,
            rope_freqs: vec_f32(g, "rope_freqs.weight")?,
            // the token table is only read a row at a time: it stays in the mmap
            ple: if cfg.n_embd_pl > 0 { Some(Ple {
                embd: Mat::load_host(g, "per_layer_token_embd.weight")?,
                proj: Mat::load(g, "per_layer_model_proj.weight")?,
                norm: vec_f32(g, "per_layer_proj_norm.weight")?,
            }) } else { None },
            layers,
            slots: vec![SlotState { toks: vec![], cache: (0..n).map(|_| Cache::default()).collect(), hidden: vec![] }],
            trace: std::env::var("STRATA_G4_TRACE").is_ok(),
            #[cfg(feature = "cvec")]
            cvec: crate::cvec::load_for_own(cfg.n_layer, cfg.n_embd, "gemma4")?,
            #[cfg(feature = "cvec")]
            cvec_on: crate::cvec::active_enabled(),
            #[cfg(feature = "cvec")]
            cvec_kv_on: crate::cvec::active_enabled(),
            cfg,
        };
        let ctx = crate::ctx_limit(model.cfg.n_ctx_train);
        model.gpu = gpu::GpuG4::open(&model, ctx, slots)?;
        Ok(model)
    }

    /// Layers a token runs through: all, or `STRATA_G4_LAYERS` of them (tests on a card smaller than the model).
    fn n_run(&self) -> usize {
        std::env::var("STRATA_G4_LAYERS").ok().and_then(|v| v.parse().ok()).unwrap_or(self.cfg.n_layer).min(self.cfg.n_layer)
    }

    #[cfg(feature = "cvec")]
    pub fn set_cvec(&mut self, host: crate::cvec::CvecHost) {
        self.cvec_on = host.default_on;
        self.cvec_kv_on = host.default_on;
        self.cvec = Some(host);
        // The resident layers do not add the vector, and their K/V cache is not the host's: start over on the host.
        if self.gpu.take().is_some() { self.reset_all(); }
    }

    #[cfg(feature = "cvec")]
    pub fn has_cvec(&self) -> bool { self.cvec.is_some() }

    #[cfg(feature = "cvec")]
    pub fn cvec_kv_on(&self) -> bool { self.cvec_kv_on }

    #[cfg(feature = "cvec")]
    pub fn set_cvec_enabled(&mut self, on: bool) {
        self.cvec_on = on;
        self.cvec_kv_on = on;
    }

    pub fn reset(&mut self) { self.reset_slot(0); }

    /// Clear the state of one slot (its KV and token history). Other slots are untouched.
    pub fn reset_slot(&mut self, slot: usize) {
        let s = &mut self.slots[slot];
        s.cache.iter_mut().for_each(|c| { c.k.clear(); c.v.clear(); c.start = 0; });
        s.toks.clear();
        s.hidden.clear();
        // Resident: the card's rows are overwritten from position 0 on the next pass, but the mirror's are not.
        if let Some(g) = self.gpu.as_mut() { g.clear_kv_mirror(slot); }
    }

    pub fn reset_all(&mut self) { for slot in 0..self.slots.len() { self.reset_slot(slot); } }

    /// The number of slots (requests) the model holds state for.
    pub fn n_slots(&self) -> usize { self.slots.len() }

    /// Add an empty slot (the scheduler does this for parallel requests; weights are shared). The resident K/V for
    /// `n` slots is grown first; a failure is returned (the scheduler turns it into a load error), not panicked on,
    /// and the slot is left unpushed.
    pub fn try_add_slot(&mut self) -> Result<usize> {
        let n = self.slots.len() + 1;
        if let Some(g) = self.gpu.as_mut() {
            g.ensure_slots(n).map_err(|e| anyhow::anyhow!("resident K/V cache for {n} slots: {e:#}"))?;
        }
        self.slots.push(SlotState { toks: vec![], cache: (0..self.cfg.n_layer).map(|_| Cache::default()).collect(), hidden: vec![] });
        Ok(n - 1)
    }

    /// The token history of a slot (the position of the next token is its length).
    pub fn toks(&self, slot: usize) -> &[u32] { &self.slots[slot].toks }

    /// The post-final-norm hidden of the slot's last token — the state the MTP drafter consumes (it belongs to
    /// the position that produced the current logits). Empty until the first step with the head on.
    pub fn slot_hidden(&self, slot: usize) -> &[f32] { &self.slots[slot].hidden }

    /// Set the slot's hidden (the MTP verify keeps the hidden of the position it settles on).
    pub fn set_slot_hidden(&mut self, slot: usize, h: Vec<f32>) { self.slots[slot].hidden = h; }

    /// Whether the layers run on the card (`STRATA_G4_RESIDENT`): the K/V caches live there, and the MTP
    /// drafter reads them through the host mirror of their owner layers (`enable_kv_mirror`, R3).
    pub fn is_resident(&self) -> bool { self.gpu.is_some() }

    /// The slots the resident K/V is reserved for (P2's auto-fit cap), or None on the host path.
    pub fn resident_kv_slots(&self) -> Option<usize> { self.gpu.as_ref().map(|g| g.kv_slots()) }

    /// The KV cache of one slot and layer: the flat `k`/`v` rows (`[pos * nkv * hd]`) and the first position
    /// kept — what the MTP drafter reads for its Q-only attention (the last sliding and full target layers).
    /// A shared-KV layer resolves to the cache of the layer that holds its K/V. Resident: the host mirror of
    /// that owner layer (`GpuG4` reads the card's cache back as the passes store it).
    pub fn kv(&self, slot: usize, il: usize) -> (&[f32], &[f32], usize) {
        if let Some(g) = &self.gpu { return g.kv(slot, self.cfg.kv_src(il)); }
        let c = &self.slots[slot].cache[self.cfg.kv_src(il)];
        (&c.k, &c.v, c.start)
    }

    /// Turn on the host K/V mirror for the resident MTP verify (R3): `layers` are the K/V owner layers the MTP
    /// drafter reads (`MtpDrafter::kv_mirror_layers`). A no-op on the host path, whose cache is what the
    /// drafter reads anyway.
    pub fn enable_kv_mirror(&mut self, layers: &[usize]) -> Result<()> {
        let Some(g) = self.gpu.as_mut() else { return Ok(()) };
        g.enable_kv_mirror(&self.cfg, layers)
    }

    /// Turn on the GPU MTP drafter (option B) of a resident decode: the `--mtp-model` assistant's layers go on the
    /// card and the drafts read the target's K/V there, so the host K/V mirror (and with it the `STRATA_G4_CHUNK`
    /// and KV-quantization limits of the host drafter's mirror) is not involved. The caller still feeds the slot
    /// hidden: `step`/`step_rows` read it back, `draft_gpu` consumes it.
    pub fn enable_gpu_mtp(&mut self, aux: &Gguf) -> Result<()> {
        let Some(g) = self.gpu.as_mut() else { return Err(anyhow::anyhow!("the GPU MTP drafter needs a resident decode")) };
        g.enable_mtp(aux, &self.cfg)
    }

    /// Whether the GPU MTP drafter is on (see `enable_gpu_mtp`).
    pub fn has_gpu_mtp(&self) -> bool { self.gpu.as_ref().map_or(false, |g| g.has_mtp()) }

    /// The GPU drafter's greedy draft after `next` on `slot` (the `MtpDrafter::propose` of the card): the slot's
    /// scaled embedding of `next` and its post-final-norm hidden — the state of the position before `next` — go
    /// into the drafter, which attends the target's K/V on the card. Call `step_rows_slot([next, d])` to verify.
    pub fn draft_gpu(&mut self, slot: usize, next: u32) -> Result<u32> {
        let (x, hidden, pos) = (self.embed(next), self.slot_hidden(slot).to_vec(), self.toks(slot).len());
        ensure!(!hidden.is_empty(), "draft_gpu: the slot has no hidden yet (a step with the head on fills it)");
        let Some(g) = self.gpu.as_mut() else { return Err(anyhow::anyhow!("draft_gpu: no resident decode")) };
        g.draft_mtp(&x, &hidden, slot, pos)
    }

    /// The GPU drafter's counters since the load (drafted, accepted).
    pub fn gpu_mtp_stats(&self) -> (u64, u64) { self.gpu.as_ref().map_or((0, 0), |g| (g.drafted(), g.accepted())) }

    /// Count one accepted GPU draft (the verify of `draft_gpu`'s proposal took).
    pub fn note_gpu_mtp_accepted(&mut self) { if let Some(g) = self.gpu.as_mut() { g.note_accepted(); } }

    /// Take the newest `drop` tokens of a slot back out: the history and the newest KV row of every layer go
    /// (an MTP verify whose draft was rejected). The sliding-window `start` stays — only the newest rows are
    /// dropped, and `start` never points past them. Resident: the card's rows are overwritten by the next step
    /// at the same position, and the K/V mirror gives its rows back.
    pub fn rollback_slot(&mut self, slot: usize, drop: usize) {
        let s = &mut self.slots[slot];
        assert!(drop <= s.toks.len(), "rollback_slot: dropping {drop} of {} tokens", s.toks.len());
        s.toks.truncate(s.toks.len() - drop);
        if let Some(g) = self.gpu.as_mut() { g.rollback_kv_mirror(slot, drop); return; }
        for il in 0..self.cfg.n_layer {
            if self.cfg.kv_src(il) != il { continue; }
            let c = &mut s.cache[il];
            let cut = drop * self.cfg.n_kv[il] * self.cfg.hd(il);
            assert!(cut <= c.k.len() && cut <= c.v.len(), "rollback_slot: layer {il} cache shorter than the history");
            c.k.truncate(c.k.len() - cut);
            c.v.truncate(c.v.len() - cut);
        }
    }

    fn tr(&self, name: &str, il: i32, v: &[f32]) {
        if let Ok(dir) = std::env::var("STRATA_G4_DUMP") {
            use std::io::Write;
            let fname = if il < 0 { format!("{dir}/{name}.f32") } else { format!("{dir}/{name}-{il}.f32") };
            let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
            std::fs::OpenOptions::new().create(true).append(true).open(fname).unwrap().write_all(&bytes).unwrap();
        }
        if self.trace {
            let n = v.len();
            let f = |i: usize| format!("{:12.4}", v[i]);
            eprintln!("TRACE {name}-{il} [{} {} {} ... {} {} {}] sum={:.6}", f(0), f(1), f(2), f(n - 3), f(n - 2), f(n - 1), v.iter().sum::<f32>());
        }
    }

    /// Trim SWA caches after a chunk ended at `end` (exclusive) has been processed by ALL layers. Only owner
    /// layers trim; shared-KV readers reuse the owner's cache, so trimming inside attention would drop rows that a
    /// later reader in the same chunk still needs.
    fn trim_swa_after_chunk(&mut self, slot: usize, end: usize) {
        let window = self.cfg.window;
        for il in 0..self.cfg.n_layer {
            if !self.cfg.swa[il] { continue; }
            let src = self.cfg.kv_src(il);
            if src != il { continue; }
            let keep = swa_keep_from(end, window);
            let c = &mut self.slots[slot].cache[src];
            if keep > c.start {
                let (nkv, hd) = (self.cfg.n_kv[il], self.cfg.hd(il));
                let drop = (keep - c.start) * nkv * hd;
                c.k.drain(..drop);
                c.v.drain(..drop);
                c.start = keep;
            }
        }
    }

    /// Attention of the `nt` tokens at positions `p0..` (the cache holds `p0` earlier rows). `h`: a normed row a
    /// token. Returns the output projection, a row a token. One token: the matvecs of decode; more: one pass of
    /// each matrix over all rows.
    fn attn(&mut self, slot: usize, il: usize, h: &[f32], p0: usize, nt: usize) -> Vec<f32> {
        let cfg = &self.cfg;
        let (nh, nkv, hd, eps) = (cfg.n_head, cfg.n_kv[il], cfg.hd(il), cfg.eps);
        let swa = cfg.swa[il];
        let l = &self.layers[il];
        let (base, factors) = if swa { (cfg.base_swa, None) } else { (cfg.base_full, Some(&self.rope_freqs[..])) };
        let src = cfg.kv_src(il);
        let own = src == il;
        let ms: Vec<_> = if own { [Some(l.wq), l.wk, l.wv].into_iter().flatten().collect() } else { vec![l.wq] };
        let mut tp = std::time::Instant::now();
        let qkv = if nt == 1 { matvec_many(&ms, h, 0) } else { matvec_rows_sets(&ms.iter().map(|&m| (m, 0)).collect::<Vec<_>>(), h, nt) };
        lap(6, &mut tp);
        let (qw, kw) = (nh * hd, nkv * hd);
        let mut q = qkv[..nt * qw].to_vec();
        let mut kraw = if own { qkv[nt * qw..nt * (qw + kw)].to_vec() } else { vec![] };
        let mut vraw = if l.wv.is_some() && own { qkv[nt * (qw + kw)..].to_vec() } else { kraw.clone() };
        // per head: RMS norm (weighted for Q and K), then rope at the token's position for Q and K
        let heads = |x: &mut [f32], per: usize, w: Option<&[f32]>, rot: bool| {
            x.par_chunks_mut(per).enumerate().for_each(|(t, xt)| {
                let mut tmp = vec![0f32; hd];
                let table = if rot { rope_table(p0 + t, hd, base, factors) } else { vec![] };
                for hx in xt.chunks_exact_mut(hd) {
                    match w { Some(w) => rms_norm_w(hx, w, eps, &mut tmp), None => rms_norm(hx, eps, &mut tmp) }
                    hx.copy_from_slice(&tmp);
                    if rot { rope_by(hx, &table); }
                }
            });
        };
        heads(&mut q, qw, Some(&l.q_norm), true);
        heads(&mut kraw, kw, Some(&l.k_norm), true);
        heads(&mut vraw, kw, None, false);
        lap(11, &mut tp);
        if own {
            let c = &mut self.slots[slot].cache[il];
            c.k.extend_from_slice(&kraw);
            c.v.extend_from_slice(&vraw);
        }
        let c = &self.slots[slot].cache[src];
        let rep = nh / nkv;
        let (ck, cv, window, s0) = (&c.k, &c.v, cfg.window, c.start);
        let mut o = vec![0f32; nt * qw];
        // a key head's `rep` query heads share one pass over its K rows and one over its V rows
        o.par_chunks_mut(rep * hd).enumerate().for_each(|(g, og)| {
            let (pos, kvh) = (p0 + g / nkv, g % nkv);
            let lo = if swa { (pos + 1).saturating_sub(window) } else { 0 };
            let np = pos + 1 - lo;
            let at = |p: usize| ((p - s0) * nkv + kvh) * hd..((p - s0) * nkv + kvh + 1) * hd;
            let mut sc = vec![0f32; rep * np];
            for i in 0..np {
                let kp = &ck[at(lo + i)];
                for r in 0..rep { sc[r * np + i] = crate::weights::dot(&q[(g * rep + r) * hd..(g * rep + r + 1) * hd], kp); }
            }
            for s in sc.chunks_exact_mut(np) {
                let mx = s.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let mut sum = 0f32;
                s.iter_mut().for_each(|s| { *s = (*s - mx).exp(); sum += *s; });
                s.iter_mut().for_each(|s| *s /= sum);
            }
            for i in 0..np {
                let vp = &cv[at(lo + i)];
                for (r, oh) in og.chunks_exact_mut(hd).enumerate() {
                    let w = sc[r * np + i];
                    oh.iter_mut().zip(vp).for_each(|(o, v)| *o += w * v);
                }
            }
        });
        lap(7, &mut tp);
        if nt == 1 {
            self.tr("attn_core", il as i32, &o);
            let mut out = vec![0f32; cfg.n_embd];
            self.layers[il].wo.matvec(&o, &mut out);
            lap(8, &mut tp);
            return out;
        }
        matvec_rows(&self.layers[il].wo, &o.chunks_exact(qw).collect::<Vec<_>>())
    }

    /// The per-layer inputs of the E models for `nt` tokens (`x`: their input rows; `ids`: the table row of each,
    /// 0 for a projector embedding as llama.cpp does): `n_layer` slices of `n_embd_pl` a token. Empty without them.
    fn ple_inputs(&self, ids: &[u32], x: &[f32]) -> Vec<f32> {
        let Some(p) = &self.ple else { return vec![] };
        let (n, npl, nl, eps) = (self.cfg.n_embd, self.cfg.n_embd_pl, self.cfg.n_layer, self.cfg.eps);
        let proj = mv(&p.proj, x, ids.len());
        let (ps, es) = (1.0 / (n as f32).sqrt(), (npl as f32).sqrt());
        let mut out = vec![0f32; ids.len() * nl * npl];
        out.par_chunks_mut(nl * npl).zip(proj.par_chunks(nl * npl)).zip(ids).for_each(|((o, pr), &id)| {
            let mut e = vec![0f32; nl * npl];
            p.embd.row_into(id as usize, &mut e);
            let (mut sc, mut nr) = (vec![0f32; npl], vec![0f32; npl]);
            for ((o, pr), e) in o.chunks_exact_mut(npl).zip(pr.chunks_exact(npl)).zip(e.chunks_exact(npl)) {
                sc.iter_mut().zip(pr).for_each(|(s, p)| *s = p * ps);
                rms_norm_w(&sc, &p.norm, eps, &mut nr);
                for j in 0..npl { o[j] = (nr[j] + e[j] * es) * std::f32::consts::FRAC_1_SQRT_2; }
            }
        });
        out
    }

    /// Layer `il`'s per-layer embedding block on the `nt` rows `x`, in place (`inp`: their `ple_inputs`).
    fn ple_layer(&self, il: usize, x: &mut [f32], inp: &[f32], nt: usize) {
        let Some((gate, proj, norm)) = &self.layers[il].ple else { return };
        let (n, npl, nl, eps) = (self.cfg.n_embd, self.cfg.n_embd_pl, self.cfg.n_layer, self.cfg.eps);
        let mut g = mv(gate, x, nt);
        g.par_chunks_mut(npl).enumerate().for_each(|(t, g)| {
            g.iter_mut().zip(&inp[(t * nl + il) * npl..]).for_each(|(g, i)| *g = gelu(*g) * i);
        });
        let p = mv(proj, &g, nt);
        x.par_chunks_mut(n).zip(p.par_chunks(n)).for_each(|(x, p)| {
            let mut t = vec![0f32; n];
            rms_norm_w(p, norm, eps, &mut t);
            x.iter_mut().zip(&t).for_each(|(x, t)| *x += t);
        });
    }

    /// Dense FFN + routed experts for one token (`x` = attention output with residual).
    fn ffn(&self, il: usize, x: &[f32]) -> Vec<f32> {
        let cfg = &self.cfg;
        let (n, eps, nff, nf) = (cfg.n_embd, cfg.eps, cfg.n_ff[il], cfg.n_ff_exp);
        let l = &self.layers[il];
        let mut nrm = vec![0f32; n];
        rms_norm_w(x, &l.ffn_norm, eps, &mut nrm);
        let act = |g: &[f32], w: usize, o: &mut [f32]| for j in 0..w { o[j] = gelu(g[j]) * g[w + j]; };
        if cfg.n_expert == 0 {
            let mut g = vec![0f32; nff];
            act(&matvec_many(&[l.gate, l.up], &nrm, 0), nff, &mut g);
            let mut mlp = vec![0f32; n];
            l.down.matvec(&g, &mut mlp);
            let mut out = vec![0f32; n];
            rms_norm_w(&mlp, &l.post_ffw_norm, eps, &mut out);
            self.tr("ffn_out", il as i32, &out);
            return out;
        }
        // router sees the unweighted-normed attention output scaled by 1/sqrt(n_embd) and the learned scale
        let mut tp = std::time::Instant::now();
        let mut t = vec![0f32; n];
        rms_norm(x, eps, &mut t);
        let s = 1.0 / (n as f32).sqrt();
        t.iter_mut().zip(l.router_scale.as_ref().expect("expert FFN has no router scale")).for_each(|(t, w)| *t *= s * w);
        let mut logits = vec![0f32; cfg.n_expert];
        l.router.as_ref().expect("expert FFN has no router").matvec(&t, &mut logits);
        lap(10, &mut tp);
        self.tr("ffn_moe_logits", il as i32, &logits);
        let sel = route(&logits, cfg.n_used);
        let ids: Vec<f32> = sel.iter().map(|s| s.0 as f32).collect();
        self.tr("ffn_moe_topk", il as i32, &ids);

        let mut moe_in = vec![0f32; n];
        rms_norm_w(x, l.pre_ffw_norm_2.as_ref().expect("expert FFN has no pre_ffw_norm_2"), eps, &mut moe_in);
        let mut cpu_sel = vec![];
        let mut gpu_sel = vec![];
        for (e, w) in sel {
            let (gu_m, dn_m) = (l.gate_up.as_ref().expect("expert FFN has no gate_up").expert(e, cfg.n_expert), l.down_exps.as_ref().expect("expert FFN has no down_exps").expert(e, cfg.n_expert));
            let sc = w * l.down_scale.as_ref().expect("expert FFN has no down_scale")[e];
            if gu_m.gpu.is_some() || dn_m.gpu.is_some() { gpu_sel.push((gu_m, dn_m, sc)); } else { cpu_sel.push((gu_m, dn_m, sc)); }
        }
        // The dense matrices and the experts on the card share two round trips (gate and up, then down), and the
        // experts that have no room on the card run on the CPU in the same time.
        let on_card = || {
            let mut tp = std::time::Instant::now();
            let (k, w) = (gpu_sel.len(), nff.max(nf));
            let ms: Vec<Mat> = [l.gate, l.up].into_iter().chain(gpu_sel.iter().map(|g| g.0)).collect();
            let gu = matvec_many(&ms, &[nrm.repeat(2), moe_in.repeat(k)].concat(), n);
            let mut a = vec![0f32; (1 + k) * w];
            act(&gu, nff, &mut a);
            for i in 0..k { act(&gu[2 * nff + i * 2 * nf..], nf, &mut a[(1 + i) * w..]); }
            let ms: Vec<Mat> = std::iter::once(l.down).chain(gpu_sel.iter().map(|g| g.1)).collect();
            let d = matvec_many(&ms, &a, w);
            lap(4, &mut tp);
            d
        };
        let on_cpu = || {
            let mut tp = std::time::Instant::now();
            if cpu_sel.is_empty() { return vec![]; }
            let dv = cpu_experts(&cpu_sel.iter().map(|s| (s.0, s.1)).collect::<Vec<_>>(), &moe_in, nf, n);
            lap(5, &mut tp);
            dv
        };
        let (d, dv) = rayon::join(on_card, on_cpu);
        let mut mlp_n = vec![0f32; n];
        rms_norm_w(&d[..n], l.post_ffw_norm_1.as_ref().expect("expert FFN has no post_ffw_norm_1"), eps, &mut mlp_n);
        self.tr("ffn_mlp", il as i32, &mlp_n);
        let mut moe = vec![0f32; n];
        for (dn, (_, _, sc)) in d[n..].chunks_exact(n).zip(&gpu_sel).chain(dv.chunks_exact(n).zip(&cpu_sel)) {
            moe.iter_mut().zip(dn).for_each(|(m, d)| *m += sc * d);
        }
        let mut moe_n = vec![0f32; n];
        rms_norm_w(&moe, l.post_ffw_norm_2.as_ref().expect("expert FFN has no post_ffw_norm_2"), eps, &mut moe_n);
        self.tr("ffn_moe", il as i32, &moe_n);
        let sum: Vec<f32> = mlp_n.iter().zip(&moe_n).map(|(a, b)| a + b).collect();
        let mut out = vec![0f32; n];
        rms_norm_w(&sum, &l.post_ffw_norm, eps, &mut out);
        out
    }

    /// `ffn` for the `nt` tokens of a prompt chunk (`x`: a row a token). Each matrix runs once on all rows, and
    /// each routed expert once on the rows of the tokens that picked it.
    fn ffn_chunk(&self, il: usize, x: &[f32], nt: usize) -> Vec<f32> {
        let cfg = &self.cfg;
        let (n, eps, nff) = (cfg.n_embd, cfg.eps, cfg.n_ff[il]);
        let l = &self.layers[il];
        // `f(row, out)` on every row
        let rows = |x: &[f32], f: &(dyn Fn(&[f32], &mut [f32]) + Sync)| {
            let mut o = vec![0f32; x.len()];
            o.par_chunks_mut(n).zip(x.par_chunks(n)).for_each(|(o, x)| f(x, o));
            o
        };
        fn split(x: &[f32], w: usize) -> Vec<&[f32]> { x.chunks_exact(w).collect() }
        let nrm = rows(x, &|x, o| rms_norm_w(x, &l.ffn_norm, eps, o));
        let gu = matvec_rows_sets(&[(l.gate, 0), (l.up, 0)], &nrm, nt);
        let (g, u) = gu.split_at(nt * nff);
        let act: Vec<f32> = g.par_iter().zip(u).map(|(g, u)| gelu(*g) * u).collect();
        let mlp = matvec_rows(&l.down, &act.chunks_exact(nff).collect::<Vec<_>>());
        if cfg.n_expert == 0 { return rows(&mlp, &|x, o| rms_norm_w(x, &l.post_ffw_norm, eps, o)); }
        let mlp_n = rows(&mlp, &|x, o| rms_norm_w(x, l.post_ffw_norm_1.as_ref().expect("expert FFN has no post_ffw_norm_1"), eps, o));

        let (s, rs) = (1.0 / (n as f32).sqrt(), l.router_scale.as_ref().expect("expert FFN has no router scale"));
        let rin = rows(x, &|x, o| { rms_norm(x, eps, o); o.iter_mut().zip(rs).for_each(|(t, w)| *t *= s * w); });
        let logits = matvec_rows(l.router.as_ref().expect("expert FFN has no router"), &split(&rin, n));
        let sels: Vec<Vec<(usize, f32)>> = logits.chunks_exact(cfg.n_expert).map(|r| route(r, cfg.n_used)).collect();
        let moe_in = rows(x, &|x, o| rms_norm_w(x, l.pre_ffw_norm_2.as_ref().expect("expert FFN has no pre_ffw_norm_2"), eps, o));

        // per expert the (token, slot) pairs that picked it; experts with a VRAM copy share GPU round trips
        let (nf, k) = (cfg.n_ff_exp, cfg.n_used);
        let mut by_e: std::collections::BTreeMap<usize, Vec<(usize, usize)>> = Default::default();
        for (t, sel) in sels.iter().enumerate() { for (j, &(e, _)) in sel.iter().enumerate() { by_e.entry(e).or_default().push((t, j)); } }
        let (gate_up, down_exps) = (l.gate_up.as_ref().expect("expert FFN has no gate_up"), l.down_exps.as_ref().expect("expert FFN has no down_exps"));
        let mut d = vec![0f32; nt * k * n];
        let (mut on_gpu, mut on_cpu) = (vec![], vec![]);
        for (e, uses) in by_e {
            let (gm, dm) = (gate_up.expert(e, cfg.n_expert), down_exps.expert(e, cfg.n_expert));
            if gm.gpu.is_some() && dm.gpu.is_some() { on_gpu.push((gm, dm, uses)); } else { on_cpu.push((gm, dm, uses)); }
        }
        let xin = |uses: &[(usize, usize)]| -> Vec<f32> { uses.iter().flat_map(|&(t, _)| moe_in[t * n..(t + 1) * n].iter().copied()).collect() };
        let acts = |y: &[f32]| -> Vec<f32> { y.par_chunks_exact(2 * nf).flat_map_iter(|g| (0..nf).map(move |j| gelu(g[j]) * g[nf + j])).collect() };
        let mut put = |uses: &[(usize, usize)], y: &[f32]| for (i, &(t, j)) in uses.iter().enumerate() {
            d[(t * k + j) * n..(t * k + j + 1) * n].copy_from_slice(&y[i * n..(i + 1) * n]);
        };
        if !on_gpu.is_empty() {
            let x: Vec<f32> = on_gpu.iter().flat_map(|e| xin(&e.2)).collect();
            let a = acts(&matvec_rows_many(&on_gpu.iter().map(|e| (e.0, e.2.len())).collect::<Vec<_>>(), &x));
            let y = matvec_rows_many(&on_gpu.iter().map(|e| (e.1, e.2.len())).collect::<Vec<_>>(), &a);
            let mut at = 0;
            for (_, _, uses) in &on_gpu { put(uses, &y[at..at + uses.len() * n]); at += uses.len() * n; }
        }
        for (gm, dm, uses) in &on_cpu {
            let a = acts(&matvec_rows(gm, &split(&xin(uses), n)));
            put(uses, &matvec_rows(dm, &split(&a, nf)));
        }
        let ds = l.down_scale.as_ref().expect("expert FFN has no down_scale");
        let (n1, n2) = (l.post_ffw_norm_2.as_ref().expect("expert FFN has no post_ffw_norm_2"), &l.post_ffw_norm);
        let mut out = vec![0f32; nt * n];
        out.par_chunks_mut(n).enumerate().for_each(|(t, o)| {
            let mut moe = vec![0f32; n];
            for (j, &(e, w)) in sels[t].iter().enumerate() {
                moe.iter_mut().zip(&d[(t * k + j) * n..(t * k + j + 1) * n]).for_each(|(m, d)| *m += w * ds[e] * d);
            }
            let mut sum = vec![0f32; n];
            rms_norm_w(&moe, n1, eps, &mut sum);
            sum.iter_mut().zip(&mlp_n[t * n..(t + 1) * n]).for_each(|(s, m)| *s += m);
            rms_norm_w(&sum, n2, eps, o);
        });
        out
    }

    /// Layer-major pass over a chunk of prompt tokens (no logits). `x`: the input row of each token.
    /// `ple_ids`: the per-layer table row of each token (`ple_inputs`).
    fn prefill_chunk(&mut self, slot: usize, toks: &[u32], mut x: Vec<f32>, ple_ids: &[u32]) {
        let (n, nt, p0, eps) = (self.cfg.n_embd, toks.len(), self.slots[slot].toks.len(), self.cfg.eps);
        self.slots[slot].toks.extend_from_slice(toks);
        let pl = self.ple_inputs(ple_ids, &x);
        for il in 0..self.n_run() {
            let mut nrm = vec![0f32; nt * n];
            nrm.par_chunks_mut(n).zip(x.par_chunks(n)).for_each(|(o, x)| rms_norm_w(x, &self.layers[il].attn_norm, eps, o));
            let mut t0 = std::time::Instant::now();
            let a = self.attn(slot, il, &nrm, p0, nt);
            lap(0, &mut t0);
            let l = &self.layers[il];
            let mut an = vec![0f32; nt * n];
            an.par_chunks_mut(n).zip(a.par_chunks(n)).zip(x.par_chunks(n)).for_each(|((o, a), x)| {
                rms_norm_w(a, &l.post_attn_norm, eps, o);
                o.iter_mut().zip(x).for_each(|(o, x)| *o += x);
            });
            let f = self.ffn_chunk(il, &an, nt);
            lap(1, &mut t0);
            let os = self.layers[il].out_scale;
            x = an.iter().zip(&f).map(|(a, f)| a + f).collect();
            self.ple_layer(il, &mut x, &pl, nt);
            x.iter_mut().for_each(|v| *v *= os);
            #[cfg(feature = "cvec")]
            if let Some(cv) = &self.cvec && self.cvec_on {
                crate::cvec::apply_cpu(&mut x, cv, il, 1, nt, true);
            }
        }
        self.trim_swa_after_chunk(slot, p0 + nt);
    }

    /// Feed a prompt and return the logits of its last token. An entry with an embedding (a vision projector
    /// row) uses it as its input, unscaled as llama.cpp does for embedding batches. The tokens before the last go
    /// in chunks of `STRATA_G4_CHUNK` (default 256; 1: one token at a time, which the traces use).
    pub fn prefill_seq(&mut self, seq: &[(u32, Option<&[f32]>)]) -> Vec<f32> {
        self.prefill_seq_slot(0, seq)
    }

    /// `prefill_seq` on one slot; the other slots keep their state.
    pub fn prefill_seq_slot(&mut self, slot: usize, seq: &[(u32, Option<&[f32]>)]) -> Vec<f32> {
        let Some((&(id, emb), head)) = seq.split_last() else { return vec![] };
        let chunk: usize = std::env::var("STRATA_G4_CHUNK").ok().and_then(|v| v.parse().ok()).unwrap_or(256);
        // Resident: the tokens before the last as batches on the card (`gpu_prefill.rs`); STRATA_G4_CHUNK=1 keeps
        // them on the one-token path.
        if chunk > 1 && !head.is_empty() && let Some(mut g) = self.gpu.take() {
            let rows = |r: std::ops::Range<usize>| -> Vec<f32> {
                head[r].iter().flat_map(|&(id, e)| match e { Some(e) => e.to_vec(), None => self.embed(id) }).collect()
            };
            let r = g.prefill(self, slot, head.len(), self.slots[slot].toks.len(), chunk, &rows);
            self.gpu = Some(g);
            r.unwrap_or_else(|e| panic!("resident prefill: {e:#}"));
            self.slots[slot].toks.extend(head.iter().map(|c| c.0));
            return match emb { Some(e) => self.step_embed_opt_slot(slot, id, e, true), None => self.step_opt_slot(slot, id, true) };
        }
        let chunk = if self.gpu.is_some() || self.trace || std::env::var_os("STRATA_G4_DUMP").is_some() { 1 } else { chunk.max(1) };
        for c in head.chunks(chunk) {
            if c.len() == 1 {
                match c[0] { (id, Some(e)) => self.step_embed_opt_slot(slot, id, e, false), (id, None) => self.step_opt_slot(slot, id, false) };
                continue;
            }
            let x: Vec<f32> = c.iter().flat_map(|&(id, e)| match e { Some(e) => e.to_vec(), None => self.embed(id) }).collect();
            let ple_ids: Vec<u32> = c.iter().map(|&(id, e)| if e.is_some() { 0 } else { id }).collect();
            self.prefill_chunk(slot, &c.iter().map(|c| c.0).collect::<Vec<_>>(), x, &ple_ids);
            crate::term::prefilled(c.len());
        }
        match emb { Some(e) => self.step_embed_opt_slot(slot, id, e, true), None => self.step_opt_slot(slot, id, true) }
    }

    /// Feed the tokens `seq[from..to]` into a slot's caches, no logits (the last token of a prompt goes through
    /// `step` for its logits, as `prefill_seq_slot` does). The scheduler calls this with a range each round so a
    /// long prompt's prefill interleaves with the decode of the other slots: the resident path chunks the range on
    /// the card (`gpu_prefill.rs`), the CPU path feeds it token by token or in `STRATA_G4_CHUNK` batches, exactly
    /// as `prefill_seq_slot` would for the same tokens.
    pub fn prefill_range_slot(&mut self, slot: usize, seq: &[(u32, Option<&[f32]>)], from: usize, to: usize) -> Result<()> {
        let range = &seq[from..to];
        if range.is_empty() { return Ok(()); }
        let chunk: usize = std::env::var("STRATA_G4_CHUNK").ok().and_then(|v| v.parse().ok()).unwrap_or(256);
        // Resident: the range as batches on the card (`gpu_prefill.rs`); STRATA_G4_CHUNK=1 keeps it on the
        // one-token path below.
        if chunk > 1 && let Some(mut g) = self.gpu.take() {
            let rows = |r: std::ops::Range<usize>| -> Vec<f32> {
                range[r].iter().flat_map(|&(id, e)| match e { Some(e) => e.to_vec(), None => self.embed(id) }).collect()
            };
            let p0 = self.slots[slot].toks.len();
            let r = g.prefill(self, slot, range.len(), p0, chunk, &rows);
            self.gpu = Some(g);
            r?;
            self.slots[slot].toks.extend(range.iter().map(|c| c.0));
            return Ok(());
        }
        let chunk = if self.gpu.is_some() || self.trace || std::env::var_os("STRATA_G4_DUMP").is_some() { 1 } else { chunk.max(1) };
        for c in range.chunks(chunk) {
            if c.len() == 1 {
                match c[0] { (id, Some(e)) => self.step_embed_opt_slot(slot, id, e, false), (id, None) => self.step_opt_slot(slot, id, false) };
                continue;
            }
            let x: Vec<f32> = c.iter().flat_map(|&(id, e)| match e { Some(e) => e.to_vec(), None => self.embed(id) }).collect();
            let ple_ids: Vec<u32> = c.iter().map(|&(id, e)| if e.is_some() { 0 } else { id }).collect();
            self.prefill_chunk(slot, &c.iter().map(|c| c.0).collect::<Vec<_>>(), x, &ple_ids);
            crate::term::prefilled(c.len());
        }
        Ok(())
    }

    pub fn step(&mut self, tok: u32) -> Vec<f32> {
        self.step_opt(tok, true)
    }

    /// `step` on one slot.
    pub fn step_slot(&mut self, slot: usize, tok: u32) -> Vec<f32> {
        self.step_opt_slot(slot, tok, true)
    }

    pub fn prefill(&mut self, toks: &[u32]) -> Vec<f32> {
        self.prefill_seq(&toks.iter().map(|&t| (t, None)).collect::<Vec<_>>())
    }

    /// Feed one token whose input embedding is supplied by the caller (the vision projector). The token
    /// id only records the sequence; the embedding is used as-is, as llama.cpp does for embedding batches.
    pub fn step_embed(&mut self, tok: u32, emb: &[f32]) -> Vec<f32> { self.step_embed_opt(tok, emb, true) }

    /// `step_embed` without the output head unless `want` is set (prompt ingestion).
    pub fn step_embed_opt(&mut self, tok: u32, emb: &[f32], want: bool) -> Vec<f32> {
        self.step_embed_opt_slot(0, tok, emb, want)
    }

    /// `step_embed_opt` on one slot.
    pub fn step_embed_opt_slot(&mut self, slot: usize, tok: u32, emb: &[f32], want: bool) -> Vec<f32> {
        assert_eq!(emb.len(), self.cfg.n_embd, "step_embed: embedding width");
        self.forward(slot, tok, emb.to_vec(), want, 0)
    }

    /// `step` without the output head unless `want` is set (prompt ingestion).
    pub fn step_opt_pub(&mut self, tok: u32, want: bool) -> Vec<f32> { self.step_opt(tok, want) }

    /// The input row of a token: its embedding times sqrt(n_embd).
    pub(super) fn embed(&self, tok: u32) -> Vec<f32> {
        let n = self.cfg.n_embd;
        let mut x = vec![0f32; n];
        self.tok_embd.row_into(tok as usize, &mut x);
        let sc = (n as f32).sqrt();
        x.iter_mut().for_each(|v| *v *= sc);
        x
    }

    fn step_opt(&mut self, tok: u32, want: bool) -> Vec<f32> {
        self.step_opt_slot(0, tok, want)
    }

    fn step_opt_slot(&mut self, slot: usize, tok: u32, want: bool) -> Vec<f32> {
        let x = self.embed(tok);
        self.forward(slot, tok, x, want, tok)
    }

    /// Several tokens of one slot in one layer-major pass — the MTP verify feeds `[next, draft]` this way, so an
    /// accepted draft costs one pass over the weights instead of two steps. Returns the logits of every row (head
    /// on, softcap applied) and the post-final-norm hidden of every row; the slot's hidden ends at the last row.
    pub fn step_rows_slot(&mut self, slot: usize, toks: &[u32]) -> (Vec<Vec<f32>>, Vec<Vec<f32>>) {
        let (n, nt, p0, eps) = (self.cfg.n_embd, toks.len(), self.slots[slot].toks.len(), self.cfg.eps);
        self.slots[slot].toks.extend_from_slice(toks);
        // Resident: the rows go through the card as one batched step (`gpu_prefill.rs`).
        if !toks.is_empty() && let Some(mut g) = self.gpu.take() {
            let rows: Vec<(usize, usize)> = (0..nt).map(|i| (slot, p0 + i)).collect();
            let mut x: Vec<f32> = Vec::with_capacity(nt * n);
            for &tok in toks { x.extend_from_slice(&self.embed(tok)); }
            let r = g.step_rows(self, &rows, &x);
            self.gpu = Some(g);
            let (logits, hidden) = r.unwrap_or_else(|e| panic!("resident batched decode: {e:#}"));
            if let Some(h) = hidden.last() { self.slots[slot].hidden.clone_from(h); }
            return (logits, hidden);
        }
        let mut x: Vec<f32> = Vec::with_capacity(nt * n);
        for &tok in toks { x.extend_from_slice(&self.embed(tok)); }
        let pl = self.ple_inputs(toks, &x);
        for il in 0..self.n_run() {
            let mut nrm = vec![0f32; nt * n];
            nrm.par_chunks_mut(n).zip(x.par_chunks(n)).for_each(|(o, x)| rms_norm_w(x, &self.layers[il].attn_norm, eps, o));
            let a = self.attn(slot, il, &nrm, p0, nt);
            let l = &self.layers[il];
            let mut an = vec![0f32; nt * n];
            an.par_chunks_mut(n).zip(a.par_chunks(n)).zip(x.par_chunks(n)).for_each(|((o, a), x)| {
                rms_norm_w(a, &l.post_attn_norm, eps, o);
                o.iter_mut().zip(x).for_each(|(o, x)| *o += x);
            });
            let f = self.ffn_chunk(il, &an, nt);
            let os = self.layers[il].out_scale;
            x = an.iter().zip(&f).map(|(a, f)| a + f).collect();
            self.ple_layer(il, &mut x, &pl, nt);
            x.iter_mut().for_each(|v| *v *= os);
            #[cfg(feature = "cvec")]
            if let Some(cv) = &self.cvec && self.cvec_on {
                crate::cvec::apply_cpu(&mut x, cv, il, 1, nt, true);
            }
        }
        self.trim_swa_after_chunk(slot, p0 + nt);
        let mut nrm = vec![0f32; nt * n];
        nrm.par_chunks_mut(n).zip(x.par_chunks(n)).for_each(|(o, x)| rms_norm_w(x, &self.out_norm, eps, o));
        let hidden: Vec<Vec<f32>> = nrm.chunks_exact(n).map(|r| r.to_vec()).collect();
        let cap = self.cfg.softcap;
        let mut logits = matvec_rows(&self.tok_embd, &nrm.chunks_exact(n).collect::<Vec<_>>());
        if cap > 0.0 { logits.iter_mut().for_each(|l| *l = cap * (*l / cap).tanh()); }
        if let Some(h) = hidden.last() { self.slots[slot].hidden.clone_from(h); }
        let logits: Vec<Vec<f32>> = logits.chunks_exact(self.cfg.n_vocab).map(|r| r.to_vec()).collect();
        (logits, hidden)
    }

    /// One batched forward over explicit rows — the primitive the MTP scheduler drives. `rows[t] = (slot, position)`
    /// is where `toks[t]` goes; a slot's rows must be consecutive in `rows`, at consecutive increasing positions
    /// starting at the slot's current length (a slot's verify puts its `[next, draft]` at `(pos, pos + 1)` next to
    /// each other, so the draft's attention reads the `next` row the same pass wrote). The tokens are appended to
    /// their slots, the weights/FFN/experts run once for the whole batch, and attention reads each slot's own KV.
    /// Returns the softcapped logits and the post-final-norm hidden of every row, in row order. The slot hidden is
    /// settled by the caller for a multi-row batch (a rejected verify rolls the draft back and keeps the hidden of
    /// the row before it); a single row takes the single-token path, which leaves it at that row, bit for bit.
    pub fn step_rows(&mut self, rows: &[(usize, usize)], toks: &[u32]) -> (Vec<Vec<f32>>, Vec<Vec<f32>>) {
        assert_eq!(rows.len(), toks.len(), "step_rows: one token per row");
        if rows.is_empty() { return (vec![], vec![]); }
        if rows.len() == 1 {
            let (slot, pos) = rows[0];
            assert_eq!(pos, self.slots[slot].toks.len(), "step_rows: the single row sits at the slot's length");
            let logits = self.step_opt_slot(slot, toks[0], true);
            let hidden = self.slots[slot].hidden.clone();
            return (vec![logits], vec![hidden]);
        }
        // each slot's rows are its current length and up, in order (a verify's two rows are consecutive)
        let mut expect: std::collections::HashMap<usize, usize> = std::collections::HashMap::new();
        for &(slot, pos) in rows {
            let e = expect.entry(slot).or_insert_with(|| self.slots[slot].toks.len());
            assert_eq!(*e, pos, "step_rows: slot {slot} rows must be consecutive, increasing positions");
            *e += 1;
        }
        let (n, nt, eps) = (self.cfg.n_embd, rows.len(), self.cfg.eps);
        for t in 0..nt { self.slots[rows[t].0].toks.push(toks[t]); }
        let mut x: Vec<f32> = Vec::with_capacity(nt * n);
        for &tok in toks { x.extend_from_slice(&self.embed(tok)); }
        // Resident: the rows go through the card as one batched step (`gpu_prefill.rs`).
        if let Some(mut g) = self.gpu.take() {
            let r = g.step_rows(self, &rows, &x);
            self.gpu = Some(g);
            let (logits, hidden) = r.unwrap_or_else(|e| panic!("resident batched decode: {e:#}"));
            if let Some(h) = hidden.last() { self.slots[rows[nt - 1].0].hidden.clone_from(h); }
            return (logits, hidden);
        }
        let pl = self.ple_inputs(toks, &x);
        for il in 0..self.n_run() {
            let mut nrm = vec![0f32; nt * n];
            nrm.par_chunks_mut(n).zip(x.par_chunks(n)).for_each(|(o, x)| rms_norm_w(x, &self.layers[il].attn_norm, eps, o));
            let a = self.attn_batch(il, rows, &nrm, nt);
            let mut an = vec![0f32; nt * n];
            an.par_chunks_mut(n).zip(a.par_chunks(n)).zip(x.par_chunks(n)).for_each(|((o, a), x)| {
                rms_norm_w(a, &self.layers[il].post_attn_norm, eps, o);
                o.iter_mut().zip(x).for_each(|(o, x)| *o += x);
            });
            let f = self.ffn_chunk(il, &an, nt);
            let os = self.layers[il].out_scale;
            x = an.iter().zip(&f).map(|(a, f)| a + f).collect();
            self.ple_layer(il, &mut x, &pl, nt);
            x.iter_mut().for_each(|v| *v *= os);
            #[cfg(feature = "cvec")]
            if let Some(cv) = &self.cvec && self.cvec_on {
                crate::cvec::apply_cpu(&mut x, cv, il, 1, nt, true);
            }
        }
        {
            let mut ends: std::collections::HashMap<usize, usize> = std::collections::HashMap::new();
            for &(slot, pos) in rows { ends.entry(slot).and_modify(|e| *e = (*e).max(pos + 1)).or_insert(pos + 1); }
            for (slot, end) in ends { self.trim_swa_after_chunk(slot, end); }
        }
        let mut nrm = vec![0f32; nt * n];
        nrm.par_chunks_mut(n).zip(x.par_chunks(n)).for_each(|(o, x)| rms_norm_w(x, &self.out_norm, eps, o));
        let hidden: Vec<Vec<f32>> = nrm.chunks_exact(n).map(|r| r.to_vec()).collect();
        let cap = self.cfg.softcap;
        let mut logits = matvec_rows(&self.tok_embd, &nrm.chunks_exact(n).collect::<Vec<_>>());
        if cap > 0.0 { logits.iter_mut().for_each(|l| *l = cap * (*l / cap).tanh()); }
        let logits: Vec<Vec<f32>> = logits.chunks_exact(self.cfg.n_vocab).map(|r| r.to_vec()).collect();
        (logits, hidden)
    }

    /// One decode step for several slots at once: `items` is one `(slot, token)` pair per request, each slot
    /// at most once (the scheduler sends one step per active slot). The weights, the FFN and the routed experts
    /// run once for the whole batch; attention reads each slot's own KV at the slot's own position. Returns
    /// the logits of every item, in order. A batch of one takes the single-token path, bit for bit. Each slot's
    /// hidden follows its row (the MTP drafter reads it; the plain path left it stale before phase 5).
    pub fn step_batch(&mut self, items: &[(usize, u32)]) -> Vec<Vec<f32>> {
        if items.is_empty() { return vec![]; }
        if items.len() == 1 {
            let (slot, tok) = items[0];
            return vec![self.step_opt_slot(slot, tok, true)];
        }
        let mut seen = std::collections::HashSet::new();
        for &(slot, _) in items { assert!(seen.insert(slot), "step_batch: slot {slot} twice in one batch"); }
        let rows: Vec<(usize, usize)> = items.iter().map(|&(slot, _)| (slot, self.slots[slot].toks.len())).collect();
        let toks: Vec<u32> = items.iter().map(|&(_, tok)| tok).collect();
        let (logits, hids) = self.step_rows(&rows, &toks);
        for (k, &(slot, _)) in items.iter().enumerate() { self.slots[slot].hidden.clone_from(&hids[k]); }
        logits
    }

    /// Attention of a batch of one token per request (`rows[t]` = (slot, position) of item `t`, `h`: the normed
    /// row of each item). Q/K/V projections run once for the batch; every item's K/V goes to its slot's cache
    /// and every item attends over its slot's rows only. Returns the output projection, a row a token.
    fn attn_batch(&mut self, il: usize, rows: &[(usize, usize)], h: &[f32], nt: usize) -> Vec<f32> {
        let cfg = &self.cfg;
        let (nh, nkv, hd, eps) = (cfg.n_head, cfg.n_kv[il], cfg.hd(il), cfg.eps);
        let swa = cfg.swa[il];
        let l = &self.layers[il];
        let (base, factors) = if swa { (cfg.base_swa, None) } else { (cfg.base_full, Some(&self.rope_freqs[..])) };
        let src = cfg.kv_src(il);
        let own = src == il;
        let ms: Vec<_> = if own { [Some(l.wq), l.wk, l.wv].into_iter().flatten().collect() } else { vec![l.wq] };
        let qkv = matvec_rows_sets(&ms.iter().map(|&m| (m, 0)).collect::<Vec<_>>(), h, nt);
        let (qw, kw) = (nh * hd, nkv * hd);
        let mut q = qkv[..nt * qw].to_vec();
        let mut kraw = if own { qkv[nt * qw..nt * (qw + kw)].to_vec() } else { vec![] };
        let mut vraw = if l.wv.is_some() && own { qkv[nt * (qw + kw)..].to_vec() } else { kraw.clone() };
        // per item: RMS norm (weighted for Q and K), then rope at the item's own position
        let heads = |x: &mut [f32], per: usize, w: Option<&[f32]>, rot: bool| {
            x.par_chunks_mut(per).enumerate().for_each(|(t, xt)| {
                let mut tmp = vec![0f32; hd];
                let table = if rot { rope_table(rows[t].1, hd, base, factors) } else { vec![] };
                for hx in xt.chunks_exact_mut(hd) {
                    match w { Some(w) => rms_norm_w(hx, w, eps, &mut tmp), None => rms_norm(hx, eps, &mut tmp) }
                    hx.copy_from_slice(&tmp);
                    if rot { rope_by(hx, &table); }
                }
            });
        };
        heads(&mut q, qw, Some(&l.q_norm), true);
        heads(&mut kraw, kw, Some(&l.k_norm), true);
        heads(&mut vraw, kw, None, false);
        // every item's K/V row goes to the end of its slot's cache
        if own {
            for t in 0..nt {
                let (slot, _) = rows[t];
                let c = &mut self.slots[slot].cache[il];
                c.k.extend_from_slice(&kraw[t * kw..(t + 1) * kw]);
                c.v.extend_from_slice(&vraw[t * kw..(t + 1) * kw]);
            }
        }
        let rep = nh / nkv;
        let mut o = vec![0f32; nt * qw];
        // a key head's `rep` query heads share one pass over its K rows and one over its V rows
        o.par_chunks_mut(rep * hd).enumerate().for_each(|(g, og)| {
            let (t, kvh) = (g / nkv, g % nkv);
            let (slot, pos) = rows[t];
            let c = &self.slots[slot].cache[src];
            let (ck, cv, s0) = (&c.k, &c.v, c.start);
            let lo = if swa { (pos + 1).saturating_sub(cfg.window) } else { 0 };
            let np = pos + 1 - lo;
            let at = |p: usize| ((p - s0) * nkv + kvh) * hd..((p - s0) * nkv + kvh + 1) * hd;
            let mut sc = vec![0f32; rep * np];
            for i in 0..np {
                let kp = &ck[at(lo + i)];
                for r in 0..rep { sc[r * np + i] = crate::weights::dot(&q[(t * nh + kvh * rep + r) * hd..(t * nh + kvh * rep + r + 1) * hd], kp); }
            }
            for s in sc.chunks_exact_mut(np) {
                let mx = s.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let mut sum = 0f32;
                s.iter_mut().for_each(|s| { *s = (*s - mx).exp(); sum += *s; });
                s.iter_mut().for_each(|s| *s /= sum);
            }
            for i in 0..np {
                let vp = &cv[at(lo + i)];
                for (r, oh) in og.chunks_exact_mut(hd).enumerate() {
                    let w = sc[r * np + i];
                    oh.iter_mut().zip(vp).for_each(|(o, v)| *o += w * v);
                }
            }
        });
        matvec_rows(&l.wo, &o.chunks_exact(qw).collect::<Vec<_>>())
    }

    /// One token, on a thread of the pool, where the fork in `ffn` costs no hand-over of the card's half.
    /// `ple_id`: the per-layer table row (`ple_inputs`).
    fn forward(&mut self, slot: usize, tok: u32, x: Vec<f32>, want: bool, ple_id: u32) -> Vec<f32> {
        let r = rayon::scope(|_| self.forward_in(slot, tok, x, want, ple_id));
        // test aid: every returned logit row appended to the file, as raw f32
        if let (Some(p), false) = (std::env::var_os("STRATA_G4_LOGITS_DUMP"), r.is_empty()) {
            use std::io::Write;
            let b: Vec<u8> = r.iter().flat_map(|v| v.to_le_bytes()).collect();
            std::fs::OpenOptions::new().create(true).append(true).open(p).and_then(|mut f| f.write_all(&b)).expect("logits dump");
        }
        r
    }

    fn forward_in(&mut self, slot: usize, tok: u32, mut x: Vec<f32>, want: bool, ple_id: u32) -> Vec<f32> {
        let n = self.cfg.n_embd;
        let pos = self.slots[slot].toks.len();
        self.slots[slot].toks.push(tok);
        if let Some(mut g) = self.gpu.take() {
            let r = g.step(self, slot, &x, pos, want);
            self.gpu = Some(g);
            let (logits, hidden) = r.unwrap_or_else(|e| panic!("resident decode: {e:#}"));
            // The hidden the MTP drafters consume, as the host path's `result_norm` below: the resident step reads
            // it back when the K/V mirror (the host drafter) or the GPU drafter is on.
            if !hidden.is_empty() { self.slots[slot].hidden.clone_from(&hidden); }
            return logits;
        }
        self.tr("inp_scaled", -1, &x);
        let pl = self.ple_inputs(&[ple_id], &x);
        let mut nrm = vec![0f32; n];
        for il in 0..self.n_run() {
            rms_norm_w(&x, &self.layers[il].attn_norm, self.cfg.eps, &mut nrm);
            let mut t0 = std::time::Instant::now();
            let a = self.attn(slot, il, &nrm, pos, 1);
            lap(0, &mut t0);
            let mut an = vec![0f32; n];
            rms_norm_w(&a, &self.layers[il].post_attn_norm, self.cfg.eps, &mut an);
            an.iter_mut().zip(&x).for_each(|(a, x)| *a += x);
            self.tr("attn_out", il as i32, &an);
            let f = self.ffn(il, &an);
            lap(1, &mut t0);
            let os = self.layers[il].out_scale;
            x = an.iter().zip(&f).map(|(a, f)| a + f).collect();
            self.ple_layer(il, &mut x, &pl, 1);
            x.iter_mut().for_each(|v| *v *= os);
            #[cfg(feature = "cvec")]
            if let Some(cv) = &self.cvec && self.cvec_on {
                crate::cvec::apply_cpu(&mut x, cv, il, 1, 1, true);
            }
            self.tr("l_out", il as i32, &x);
        }
        self.trim_swa_after_chunk(slot, pos + 1);
        if !want { return vec![]; }
        let mut t0 = std::time::Instant::now();
        rms_norm_w(&x, &self.out_norm, self.cfg.eps, &mut nrm);
        // The hidden the MTP drafter consumes: the post-final-norm state of the position these logits come from.
        self.slots[slot].hidden.clone_from(&nrm);
        self.tr("result_norm", -1, &nrm);
        let mut logits = vec![0f32; self.cfg.n_vocab];
        self.tok_embd.matvec(&nrm, &mut logits);
        let cap = self.cfg.softcap;
        if cap > 0.0 { logits.iter_mut().for_each(|l| *l = cap * (*l / cap).tanh()); }
        lap(2, &mut t0);
        self.tr("result_output", -1, &logits);
        logits
    }
}

/// The outputs (`n` floats each, back to back) of the experts `sel` (gate_up, down) on `x`, on the CPU: integer dots
/// on Q8_K activations where the types have them, as llama.cpp's CPU path.
fn cpu_experts(sel: &[(Mat, Mat)], x: &[f32], nf: usize, n: usize) -> Vec<f32> {
    let act = |g: &[f32], w: usize, o: &mut [f32]| for j in 0..w { o[j] = gelu(g[j]) * g[w + j]; };
    let k = sel.len();
    for (g, d) in sel { g.prefetch_expert(0, 1); d.prefetch_expert(0, 1); }
    use crate::cpu_moe::{int_dot, quantize_q8k};
    let (Some(dgu), Some(ddn)) = (int_dot(sel[0].0.ty), int_dot(sel[0].1.ty)) else {
        // An expert type with no integer kernel (BF16 experts of a UD-Q8_K_XL file): each expert through
        // Mat::matvec, which takes every type.
        return sel.iter().flat_map(|(g, d)| {
            let mut gu = vec![0f32; 2 * nf];
            g.matvec(x, &mut gu);
            let mut a = vec![0f32; nf];
            act(&gu, nf, &mut a);
            let mut o = vec![0f32; n];
            d.matvec(&a, &mut o);
            o
        }).collect();
    };
    let xq = quantize_q8k(x);
    let mut gu = vec![0f32; k * 2 * nf];
    gu.par_chunks_mut(16).enumerate().for_each(|(c, ys)| for (j, v) in ys.iter_mut().enumerate() {
        let i = c * 16 + j;
        let (m, r) = (&sel[i / (2 * nf)].0, i % (2 * nf));
        let rb = m.data.len() / m.rows;
        *v = dgu(&m.data[r * rb..(r + 1) * rb], &xq);
    });
    let aq: Vec<_> = gu.chunks_exact(2 * nf).map(|g| {
        let mut a = vec![0f32; nf];
        act(g, nf, &mut a);
        quantize_q8k(&a)
    }).collect();
    let mut dv = vec![0f32; k * n];
    dv.par_chunks_mut(16).enumerate().for_each(|(c, ys)| for (j, v) in ys.iter_mut().enumerate() {
        let i = c * 16 + j;
        let (m, r) = (&sel[i / n].1, i % n);
        let rb = m.data.len() / m.rows;
        *v = ddn(&m.data[r * rb..(r + 1) * rb], &aq[i / n]);
    });
    dv
}

/// softmax over all experts, top `k` by probability (ties to the lower index), weights = their probs normalised by the sum (clamped like ggml).
pub fn route(logits: &[f32], k: usize) -> Vec<(usize, f32)> {
    let mx = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut p: Vec<f32> = logits.iter().map(|&l| (l - mx).exp()).collect();
    let s: f32 = p.iter().sum();
    p.iter_mut().for_each(|v| *v /= s);
    let mut idx: Vec<usize> = (0..p.len()).collect();
    idx.sort_by(|&a, &b| p[b].partial_cmp(&p[a]).unwrap().then(a.cmp(&b)));
    idx.truncate(k);
    let sum = idx.iter().map(|&i| p[i]).sum::<f32>().max(6.103_515_6e-5);
    idx.into_iter().map(|i| (i, p[i] / sum)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn route_normalises_top_k() {
        let r = route(&[0.0, 2.0, 1.0, 2.0], 2);
        assert_eq!(r.iter().map(|x| x.0).collect::<Vec<_>>(), vec![1, 3]);
        assert!((r.iter().map(|x| x.1).sum::<f32>() - 1.0).abs() < 1e-6);
    }
    const MODELS: &[&str] = &[
        "/root/models/gemma-4-unified-0.8B-tiny.Q2_K.gguf",
        "/root/models/gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf",
        "/root/models/gemma-4-E2B-it-Q4_0.gguf",
        "/home/vasylt/models/gemma4-uv-0.8b/gemma-4-unified-0.8B-tiny.Q2_K.gguf",
        "/home/vasylt/models/gemma4-26b/gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf",
        "/home/vasylt/models/gemma4-e2b/gemma-4-E2B-it-Q4_0.gguf",
    ];
    /// A prompt fed as one chunk gives the bits of the token-by-token pass on the CPU (the dense tiny model, the
    /// E2B with per-layer embeddings, and the 26B with experts; a model that is not on this machine is skipped).
    #[test]
    fn chunked_prefill_matches_token_by_token() {
        for path in MODELS {
            let Ok(g) = Gguf::open(std::path::Path::new(path)) else { continue };
            let toks: Vec<u32> = (0..12).map(|i| 2 + i * 977).collect();
            let (mut a, mut b) = (Gemma4Model::new(&g).unwrap(), Gemma4Model::new(&g).unwrap());
            for &t in &toks[..11] { a.step_opt(t, false); }
            let x = toks[..11].iter().flat_map(|&t| b.embed(t)).collect();
            b.prefill_chunk(0, &toks[..11], x, &toks[..11]);
            assert_eq!(a.step(toks[11]), b.step(toks[11]), "{path}");
        }
    }
    #[test]
    fn rope_pos0_is_identity() {
        let mut x = [1.0, 2.0, 3.0, 4.0];
        rope_by(&mut x, &rope_table(0, 4, 10000.0, None));
        assert_eq!(x, [1.0, 2.0, 3.0, 4.0]);
    }
    /// One decode step for several slots equals the same steps run slot by slot: positions, per-slot KV and
    /// the logits all match (tiny model; skipped when it is not on this machine).
    #[test]
    fn step_batch_matches_slot_by_slot() {
        for path in MODELS {
            let Ok(g) = Gguf::open(std::path::Path::new(path)) else { continue };
            let (ta, tb): (Vec<u32>, Vec<u32>) = ((0..10).map(|i| 2 + i * 977).collect(), (0..6).map(|i| 5 + i * 613).collect());
            let (mut batch, mut single) = (Gemma4Model::new(&g).unwrap(), Gemma4Model::new(&g).unwrap());
            batch.try_add_slot().unwrap(); single.try_add_slot().unwrap();
            for &t in &ta { batch.step_opt_slot(0, t, false); single.step_opt_slot(0, t, false); }
            for &t in &tb { batch.step_opt_slot(1, t, false); single.step_opt_slot(1, t, false); }
            // both slots step at once, then one slot alone, then both again (different lengths per slot)
            let (t0, t1) = (ta[0] + 7, tb[0] + 11);
            let lb = batch.step_batch(&[(0, t0), (1, t1)]);
            let ls = [single.step_opt_slot(0, t0, true), single.step_opt_slot(1, t1, true)];
            assert_eq!(lb, ls.to_vec(), "{path} batch != slot-by-slot");
            let l1 = batch.step_batch(&[(1, t0 + 3)]);
            assert_eq!(l1, vec![single.step_opt_slot(1, t0 + 3, true)], "{path} single-item batch");
            assert_eq!(batch.slots[0].toks.len(), ta.len() + 1);
            assert_eq!(batch.slots[1].toks.len(), tb.len() + 2);
        }
    }
    /// The fused multi-row pass of the MTP verify gives the bits of the same tokens fed one by one — per-row logits
    /// and post-final-norm hidden (the 26B Q4_K settles the `matvec_rows` vs `matvec` question empirically), and a
    /// rolled-back draft leaves the model where the token-by-token pass would be. Models missing here are skipped.
    #[test]
    fn step_rows_slot_matches_sequential() {
        for path in MODELS {
            let Ok(g) = Gguf::open(std::path::Path::new(path)) else { continue };
            let toks: Vec<u32> = (0..10).map(|i| 2 + i * 977).collect();
            let (mut a, mut b) = (Gemma4Model::new(&g).unwrap(), Gemma4Model::new(&g).unwrap());
            for &t in &toks[..8] { a.step_opt(t, false); b.step_opt(t, false); }
            let bits = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>();
            let l0 = a.step(toks[8]);
            let h0 = a.slot_hidden(0).to_vec();
            let l1 = a.step(toks[9]);
            let (lgs, hids) = b.step_rows_slot(0, &toks[8..]);
            assert_eq!(bits(&lgs[0]), bits(&l0), "{path} row 0 logits");
            assert_eq!(bits(&hids[0]), bits(&h0), "{path} row 0 hidden");
            assert_eq!(bits(&lgs[1]), bits(&l1), "{path} row 1 logits");
            assert_eq!(bits(&hids[1]), bits(a.slot_hidden(0)), "{path} row 1 hidden");
            assert_eq!(b.toks(0), a.toks(0), "{path} history");
            // the rejected draft taken back out: the next step equals a model that never saw it
            let mut c = Gemma4Model::new(&g).unwrap();
            for &t in &toks[..9] { c.step_opt(t, false); }
            b.rollback_slot(0, 1);
            assert_eq!(b.step(toks[9]), c.step(toks[9]), "{path} rollback");
        }
    }
    /// The scheduler drives one batched forward (`step_rows`) that mixes a slot's verify rows with other slots'
    /// plain steps. This checks the bits: a slot's `[next, draft]` at consecutive positions equals the same tokens
    /// fed one by one (and equals the single-slot `step_rows_slot`), and a mixed batch equals the per-slot
    /// sequential pass. Models missing here are skipped.
    #[test]
    fn step_rows_matches_sequential() {
        for path in MODELS {
            let Ok(g) = Gguf::open(std::path::Path::new(path)) else { continue };
            let bits = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>();
            let toks: Vec<u32> = (0..10).map(|i| 2 + i * 977).collect();
            let other: Vec<u32> = (0..9).map(|i| 5 + i * 613).collect();
            // one slot: the verify rows equal two sequential steps and the single-slot fused pass. One model
            // instance, reset between passes (the 26B is 14 GB and cargo test runs the model tests in parallel).
            let mut a = Gemma4Model::new(&g).unwrap();
            for &t in &toks[..8] { a.step_opt(t, false); }
            let (l0, h0) = (a.step(toks[8]), a.slot_hidden(0).to_vec());
            let (l1, h1) = (a.step(toks[9]), a.slot_hidden(0).to_vec());
            let hist = a.toks(0).to_vec();
            a.reset();
            for &t in &toks[..8] { a.step_opt(t, false); }
            let (lgs, hids) = a.step_rows(&[(0, 8), (0, 9)], &toks[8..]);
            assert_eq!(bits(&lgs[0]), bits(&l0), "{path} verify row 0 logits");
            assert_eq!(bits(&hids[0]), bits(&h0), "{path} verify row 0 hidden");
            assert_eq!(bits(&lgs[1]), bits(&l1), "{path} verify row 1 logits");
            assert_eq!(bits(&hids[1]), bits(&h1), "{path} verify row 1 hidden");
            assert_eq!(a.toks(0), &hist[..], "{path} verify history");
            a.reset();
            for &t in &toks[..8] { a.step_opt(t, false); }
            let (lg2, hi2) = a.step_rows_slot(0, &toks[8..]);
            assert_eq!(lgs, lg2, "{path} step_rows == step_rows_slot logits");
            assert_eq!(hids, hi2, "{path} step_rows == step_rows_slot hidden");
            // a mixed batch: slot 0 verifies [toks[8], toks[9]], slot 1 plainly steps other[8]
            a.reset_all(); a.try_add_slot().unwrap();
            for &t in &toks[..8] { a.step_opt_slot(0, t, false); }
            for &t in &other[..8] { a.step_opt_slot(1, t, false); }
            let r1 = a.step_opt_slot(1, other[8], true);
            let r0 = (a.step_opt_slot(0, toks[8], true), a.step_opt_slot(0, toks[9], true));
            let (h1m, t0r, t1r) = (a.slot_hidden(1).to_vec(), a.toks(0).to_vec(), a.toks(1).to_vec());
            a.reset_all();
            for &t in &toks[..8] { a.step_opt_slot(0, t, false); }
            for &t in &other[..8] { a.step_opt_slot(1, t, false); }
            let (lgs, hids) = a.step_rows(&[(0, 8), (0, 9), (1, 8)], &[toks[8], toks[9], other[8]]);
            assert_eq!(bits(&lgs[0]), bits(&r0.0), "{path} mixed slot 0 row 0 logits");
            assert_eq!(bits(&lgs[1]), bits(&r0.1), "{path} mixed slot 0 row 1 logits");
            assert_eq!(bits(&lgs[2]), bits(&r1), "{path} mixed slot 1 logits");
            assert_eq!(bits(&hids[2]), bits(&h1m), "{path} mixed slot 1 hidden");
            assert_eq!(a.toks(0), &t0r[..], "{path} mixed slot 0 history");
            assert_eq!(a.toks(1), &t1r[..], "{path} mixed slot 1 history");
        }
    }
    /// Feeding a prompt in two ranges then stepping its last token gives the bits of `prefill_seq_slot` on the
    /// same prompt (the scheduler's interleave feeds the ranges a slice per round; models missing here are
    /// skipped).
    #[test]
    fn prefill_range_matches_whole() {
        for path in MODELS {
            let Ok(g) = Gguf::open(std::path::Path::new(path)) else { continue };
            let bits = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>();
            let toks: Vec<u32> = (0..12).map(|i| 2 + i * 977).collect();
            let seq: Vec<(u32, Option<&[f32]>)> = toks.iter().map(|&t| (t, None)).collect();
            let mut a = Gemma4Model::new(&g).unwrap();
            a.try_add_slot().unwrap();
            let whole = a.prefill_seq_slot(0, &seq);
            let hist = a.toks(0).to_vec();
            a.reset();
            // the first 7 tokens, then 4 more (the range boundaries need not align with the chunk size), then
            // the last token stepped for its logits
            a.prefill_range_slot(0, &seq, 0, 7).unwrap();
            a.prefill_range_slot(0, &seq, 7, 11).unwrap();
            let last = a.step_opt_slot(0, toks[11], true);
            assert_eq!(bits(&last), bits(&whole), "{path} range vs whole logits");
            assert_eq!(a.toks(0), &hist[..], "{path} range vs whole history");
        }
    }
    /// The sliding-window trim never drops a row a future token can read, and keeps at most `window` rows.
    #[test]
    fn swa_trim_bounds_and_covers() {
        for (end, window) in [(0, 16), (5, 16), (100, 16), (1000, 1024), (usize::MAX / 2, 1024)] {
            let start = swa_keep_from(end, window);
            assert!(end.saturating_sub(start) <= window, "end {end} window {window}");
            for q in end..end.saturating_add(64) {
                let lo = (q + 1).saturating_sub(window);
                assert!(lo >= start, "q {q} lo {lo} start {start}");
            }
        }
    }
}
