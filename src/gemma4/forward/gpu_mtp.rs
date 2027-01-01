//! The MTP drafter of the resident decode (option B): the `gemma4-assistant` head's four small dense layers run
//! on the card and guess the token after `next`. It has no K/V of its own: its sliding layer attends to the cache
//! of the target's last sliding layer and its full layer to that of the target's last layer, both read on the
//! card — so, unlike the host drafter (`../mtp.rs`, option A), the resident decode needs no host K/V mirror for
//! it. The hidden is the slot's: `Gemma4Model::draft_gpu` hands over the post-final-norm state of the position
//! before `next` (the one `MtpDrafter::propose` reads too).
//!
//! The draft runs at the position of the token it starts from, which the target has not been fed: the query ropes
//! at that position and the keys end one row before it (the window of `next`, which has no key yet), as
//! llama.cpp's drafter does — the host one ropes at the hidden's position, a row earlier. One draft per verify,
//! as on the host path: `post_projection` is not loaded (it would feed the drafter its own hidden for multi-step
//! drafts).
use super::{GpuG4, up_t, up_v};
use super::super::Gemma4Config;
use crate::backend::{Backend, Buf, GpuTensor, att_gqa_min};
use crate::deepseek::mat::{Mat, vec_f32};
use crate::gguf::Gguf;
use anyhow::{Context, Result, ensure};

/// Candidates a draft's top-k is taken over; the first is the draft.
const TOP: usize = 10;

struct DLayer {
    /// the target layer whose K/V the draft reads (the last target layer of the same window type, as
    /// `MtpDrafter::new` picks them, resolved to its K/V owner)
    il: usize,
    swa: bool,
    /// the head dim of this layer's window type
    hd: usize,
    /// the KV heads of the target layer
    nkv: usize,
    /// the rope base of this layer's window type
    base: f32,
    /// the rope pairs that turn: all of them sliding, up to the first huge frequency full
    hi: usize,
    attn_norm: Buf,
    q_norm: Buf,
    wq: GpuTensor,
    wo: GpuTensor,
    post_attn_norm: Buf,
    ffn_norm: Buf,
    gate: GpuTensor,
    up: GpuTensor,
    down: GpuTensor,
    post_ffw_norm: Buf,
    out_scale: f32,
}

pub(super) struct Drafter {
    /// the assistant's width
    n: usize,
    /// the target's width: each half of the input concat
    ne: usize,
    nff: usize,
    /// the head count, equal to the target's (checked at open)
    nh: usize,
    n_vocab: usize,
    window: usize,
    eps: f32,
    layers: Vec<DLayer>,
    pre: GpuTensor,
    out: GpuTensor,
    out_norm: Buf,
    /// i32 [position, 0]; [last key position, 0]; [its cache row, 0] in a compacted sliding layer
    step: Buf, last: Buf, last_row: Buf,
    /// The input: the token's embedding, then the hidden row.
    xh: Buf,
    x: Buf, xn: Buf, tmp: Buf, tmp2: Buf, g: Buf, u: Buf, logits: Buf,
}

impl Drafter {
    /// The drafter of the assistant `g` for the target `cfg` with `n_run` resident layers, uploaded to `be`.
    pub fn new(be: &dyn Backend, g: &Gguf, cfg: &Gemma4Config, n_run: usize) -> Result<Drafter> {
        let arch = g.get("general.architecture")?.as_str().unwrap_or("");
        ensure!(arch == "gemma4-assistant", "'{arch}' is not a Gemma 4 MTP drafter (gemma4-assistant)");
        let u = |s: &str| -> Result<usize> { let k = format!("{arch}.{s}"); Ok(g.get(&k)?.as_u64().context(k)? as usize) };
        let (n, nff, nl) = (u("embedding_length")?, u("feed_forward_length")?, u("block_count")?);
        ensure!(u("embedding_length_out")? == cfg.n_embd, "the drafter is for a model of width {}, not {}", u("embedding_length_out")?, cfg.n_embd);
        ensure!(u("attention.sliding_window")? == cfg.window && u("attention.head_count")? == cfg.n_head
            && u("attention.key_length")? == cfg.hd_full && u("attention.key_length_swa")? == cfg.hd_swa, "the drafter's attention does not fit this model");
        ensure!(n_run == cfg.n_layer && cfg.n_layer >= 2, "drafts need the whole model resident");
        let base = |s: &str| -> Result<f32> { let k = format!("{arch}.rope.{s}"); g.get(&k)?.as_f32().context(k) };
        ensure!(base("freq_base")? == cfg.base_full && base("freq_base_swa")? == cfg.base_swa, "the drafter's rope does not fit this model");
        let swa: Vec<bool> = g.get(&format!("{arch}.attention.sliding_window_pattern"))?.as_arr().context("sliding_window_pattern")?.iter()
            .map(|v| v.as_u64().map(|b| b != 0).context("sliding_window_pattern")).collect::<Result<_>>()?;
        ensure!(swa.len() == nl, "sliding_window_pattern has {} entries for {nl} layers", swa.len());
        let eps = g.get(&format!("{arch}.attention.layer_norm_rms_epsilon"))?.as_f32().context("layer_norm_rms_epsilon")?;
        let freqs = vec_f32(g, "rope_freqs.weight")?;
        let rot = freqs.iter().take_while(|&&f| f == 1.0).count();
        ensure!(freqs.len() == cfg.hd_full / 2 && freqs[rot..].iter().all(|&f| f >= 1e20), "rope_freqs is not 1 up to a pair and huge after it");
        let t = |name: String, rows: usize, cols: usize| -> Result<GpuTensor> {
            let w = Mat::load_host(g, &name)?;
            ensure!((w.rows, w.cols) == (rows, cols), "{name} is {} x {}, not {rows} x {cols}", w.rows, w.cols);
            up_t(be, &w)
        };
        let layers = swa.iter().enumerate().map(|(il, &swa)| {
            let hd = if swa { cfg.hd_swa } else { cfg.hd_full };
            let qw = cfg.n_head * hd;
            // the KV source: the LAST target layer of the same window type (as `MtpDrafter::new`), resolved to its owner
            let lt = cfg.swa.iter().rposition(|&s| s == swa).with_context(|| format!("no target layer of window type {swa}"))?;
            let src = cfg.kv_src(lt);
            ensure!(cfg.hd(lt) == hd, "assistant layer {il} head dim {hd} != target layer {lt} {}", cfg.hd(lt));
            let m = |s: &str, rows: usize, cols: usize| t(format!("blk.{il}.{s}.weight"), rows, cols);
            let v = |s: &str| up_v(be, &vec_f32(g, &format!("blk.{il}.{s}.weight"))?);
            Ok(DLayer {
                il: src, swa, hd, nkv: cfg.n_kv[src],
                base: if swa { cfg.base_swa } else { cfg.base_full },
                hi: if swa { hd / 2 } else { rot },
                attn_norm: v("attn_norm")?, q_norm: v("attn_q_norm")?, wq: m("attn_q", qw, n)?, wo: m("attn_output", n, qw)?,
                post_attn_norm: v("post_attention_norm")?, ffn_norm: v("ffn_norm")?,
                gate: m("ffn_gate", nff, n)?, up: m("ffn_up", nff, n)?, down: m("ffn_down", n, nff)?,
                post_ffw_norm: v("post_ffw_norm")?, out_scale: vec_f32(g, &format!("blk.{il}.layer_output_scale.weight"))?[0],
            })
        }).collect::<Result<Vec<_>>>()?;
        let z = |n: usize| be.zeros::<f32>(n);
        let zi = || be.zeros::<i32>(2);
        Ok(Drafter {
            n, ne: cfg.n_embd, nff, nh: cfg.n_head, n_vocab: cfg.n_vocab, window: cfg.window, eps,
            layers,
            pre: t("nextn.pre_projection.weight".into(), n, 2 * cfg.n_embd)?,
            out: t("token_embd.weight".into(), cfg.n_vocab, n)?,
            out_norm: up_v(be, &vec_f32(g, "output_norm.weight")?)?,
            step: zi()?, last: zi()?, last_row: zi()?,
            xh: z(2 * cfg.n_embd)?, x: z(n)?, xn: z(n)?, tmp: z(n)?, tmp2: z(n)?, g: z(nff)?, u: z(nff)?, logits: z(cfg.n_vocab)?,
        })
    }
}

impl GpuG4 {
    /// Turn the MTP drafter on (option B): the assistant's weights go on the card next to the target's, and the
    /// drafts read the target's K/V there — the host K/V mirror of the host drafter is not involved.
    pub fn enable_mtp(&mut self, g: &Gguf, cfg: &Gemma4Config) -> Result<()> {
        ensure!(self.mtp.is_none(), "the MTP drafter is already on");
        self.mtp = Some(Drafter::new(self.be.as_ref(), g, cfg, self.n_run)?);
        Ok(())
    }

    pub fn has_mtp(&self) -> bool { self.mtp.is_some() }

    /// Drafts proposed and accepted since the load (the `STRATA_G4_MTP_STATS` counters).
    pub fn drafted(&self) -> u64 { self.drafted as u64 }
    pub fn accepted(&self) -> u64 { self.accepted as u64 }
    pub fn note_accepted(&mut self) { self.accepted += 1; }

    /// The greedy draft after `next` on `slot`: `x` is the scaled embedding of `next` and `hidden` the slot's
    /// post-final-norm state of the position before it, `pos` the position `next` sits at (the slot's token
    /// count). The query ropes at `pos` and attends the keys up to `pos - 1`, the last row the target stored; the
    /// draft reads the target's K/V on the card, so no host mirror is involved. The decode's Q and attention
    /// scratch is borrowed between steps, never inside one.
    pub fn draft_mtp(&mut self, x: &[f32], hidden: &[f32], slot: usize, pos: usize) -> Result<u32> {
        let d = self.mtp.as_ref().context("draft_mtp: no MTP drafter (call enable_mtp first)")?;
        ensure!(slot < self.kv_slots, "draft_mtp: slot {slot} has no K/V cache (call ensure_slots)");
        ensure!(pos >= 1 && pos - 1 >= self.drop[slot], "draft_mtp: position {pos} has no key before it");
        let (be, ne, nh, eps, window, n_vocab) = (self.be.as_ref(), d.ne, d.nh, d.eps, d.window, d.n_vocab);
        let a = |b: &Buf| b.addr();
        be.put(&[pos as i32, 0], &d.step, 0)?;
        be.put(&[pos as i32 - 1, 0], &d.last, 0)?;
        be.put(&[(pos - 1 - self.drop[slot]) as i32, 0], &d.last_row, 0)?;
        // xh = [embed(next); hidden]: the drafter's input concat
        be.put(x, &d.xh, 0)?;
        be.put(hidden, &d.xh, ne)?;
        let gq = { let t = att_gqa_min(); if pos + 1 < t as usize { i32::MAX } else { 0 } };
        be.gemv(&d.pre, a(&d.xh), a(&d.x))?;
        for dl in &d.layers {
            let l = &self.layers[dl.il];
            be.rms_norm(a(&d.x), d.n, a(&dl.attn_norm), a(&d.xn), d.n, d.n, 1, eps)?;
            be.gemv(&dl.wq, a(&d.xn), a(&self.q))?;
            be.rms_norm(a(&self.q), dl.hd, a(&dl.q_norm), a(&self.q2), dl.hd, dl.hd, nh, eps)?;
            be.rope_pairs(a(&self.q2), dl.hd, nh, nh, dl.hd, a(&d.step), dl.base, 0, dl.hi)?;
            // The window of `pos` holds `pos` itself, which has no key yet: one row less, up to the last key.
            let (last, win) = match (dl.swa, self.swa_compact) {
                (true, true) => (a(&d.last_row), window - 1),
                (true, false) => (a(&d.last), window - 1),
                (false, _) => (a(&d.last), 0),
            };
            be.attn_decode_gq(a(&self.q2), a(&l.kc[slot]), a(&l.vc[slot]), 0, a(&self.ao), a(&self.part), last, nh, dl.nkv, dl.hd, 1.0, gq, 1, 0, win)?;
            be.gemv(&dl.wo, a(&self.ao), a(&d.tmp))?;
            be.rms_norm(a(&d.tmp), d.n, a(&dl.post_attn_norm), a(&d.tmp2), d.n, d.n, 1, eps)?;
            be.add(a(&d.x), a(&d.tmp2), d.n)?;
            be.rms_norm(a(&d.x), d.n, a(&dl.ffn_norm), a(&d.xn), d.n, d.n, 1, eps)?;
            be.gemv(&dl.gate, a(&d.xn), a(&d.g))?;
            be.gemv(&dl.up, a(&d.xn), a(&d.u))?;
            be.geglu(a(&d.g), d.nff, a(&d.u), d.nff, d.nff, 1)?;
            be.gemv(&dl.down, a(&d.g), a(&d.tmp))?;
            be.rms_norm(a(&d.tmp), d.n, a(&dl.post_ffw_norm), a(&d.tmp2), d.n, d.n, 1, eps)?;
            be.add_scale(a(&d.x), a(&d.tmp2), d.n, dl.out_scale)?;
        }
        be.rms_norm(a(&d.x), d.n, a(&d.out_norm), a(&d.xn), d.n, d.n, 1, eps)?;
        be.gemv(&d.out, a(&d.xn), a(&d.logits))?;
        // No softcap on the draft logits: the accept decision reads the target's logits, and softcap is monotone.
        let top = match be.topk_rows(a(&d.logits), n_vocab, 1, TOP)? {
            Some(t) => t,
            None => { be.sync()?; top_of(&be.get::<f32>(&d.logits, 0, n_vocab)?, TOP) }
        };
        self.drafted += 1;
        Ok(top[0].0)
    }
}

/// The `k` largest of `x` with their indices, largest first, the first index on ties.
fn top_of(x: &[f32], k: usize) -> Vec<(u32, f32)> {
    let mut top: Vec<(u32, f32)> = Vec::with_capacity(k + 1);
    for (i, &v) in x.iter().enumerate() {
        if top.len() == k && v <= top[k - 1].1 { continue; }
        let at = top.partition_point(|t| t.1 >= v);
        top.insert(at, (i as u32, v));
        top.truncate(k);
    }
    top
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn top_of_keeps_the_largest_and_the_first_on_ties() {
        assert_eq!(top_of(&[1.0, 5.0, 3.0, 5.0, 4.0], 3), [(1, 5.0), (3, 5.0), (4, 4.0)]);
        assert_eq!(top_of(&[1.0, 2.0], 3), [(1, 2.0), (0, 1.0)]);
    }
}