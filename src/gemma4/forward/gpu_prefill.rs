//! Batched prompt prefill for the resident decode (`gpu.rs`): a chunk of prompt tokens goes through each layer once
//! as an `nt`-row batch with the ops the Qwen prefill (`gpu_model/prefill.rs`) uses, and writes the K/V cache that
//! `GpuG4::step` continues from (same layout, same positions). No new kernels: no prefill attention kernel takes head
//! size 512, so the full-attention layers run the decode attention with one query row a token. The routed experts
//! outside the pool slots are copied into a staging area for the chunk, as Qwen's prefill does.
use super::{GLayer, GMoe, GpuG4};
use crate::backend::{ATT_SPLITS, Backend, Buf, GEMM_BM, GpuTensor, SAME_X, att_gqa_min};
use crate::gemma4::forward::Gemma4Model;
use anyhow::{Context, Result, ensure};

/// Rows a sliding-window layer's keys start on: a multiple of this, so the kernel's key tiles stay aligned.
pub(super) const SWA_KEY_STEP: usize = 128;
/// Query rows a full-attention call takes: its split partials are about 1 MB a row at head size 512.
const ATT_ROWS: usize = 32;

/// Full-attention prefill through a prefill attention kernel at head size 512 instead of the decode-attention
/// fallback per-row scan. Modes (STRATA_G4_PREFILL_ATTN): "decode" (default/fallback), "tile" (WS3 tiled kernel),
/// "llama" (scalar f32 llama prefill kernel; needs STRATA_VK_PREFILL_LLAMA=1 to select kernel in Vulkan).
/// Backward compat: STRATA_G4_PREFILL_TILE=1 => "tile".
fn prefill_tile512() -> bool {
    static M: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *M.get_or_init(|| {
        if let Ok(v) = std::env::var("STRATA_G4_PREFILL_ATTN") {
            return matches!(v.as_str(), "tile" | "llama");
        }
        std::env::var("STRATA_G4_PREFILL_TILE").ok().as_deref() == Some("1")
    })
}

/// Experts staged per group when a layer routes to experts outside the slots; staging holds `STAGE_GROUPS` groups.
const STAGE: usize = 16;
const STAGE_GROUPS: usize = 3;

/// A dense projection of a batch of `t` rows. The batched GEMM is pathological on a handful of rows — it tiles for
/// hundreds, and on an MI50 a two-row verify pass costs about four times the single-token chain — so a batch of at
/// most `TMAX` rows streams the weights once through the decode path's GEMV (the same kernels `GpuG4::step` already
/// runs on the same matrices, `act` aside: the GEMV quantizes x itself, per call), while a larger batch reads the
/// weights once for the whole chunk and the GEMM wins. An adapter keeps the GEMM, which owns its fusion.
fn dense(be: &dyn Backend, w: &GpuTensor, t: usize, x: u64, xs: usize, y: u64, ys: usize, act: i32) -> Result<()> {
    if t <= crate::cpu_worker::TMAX && w.adapter.is_none() {
        be.gemvn(w, x, xs, y, ys, t)
    } else {
        be.gemm_dense(w, t, x, xs, y, ys, act)
    }
}

/// Scratch of the prefill, `c` tokens a chunk. Allocated at the load before the expert slots, which get the rest.
pub(super) struct Pf {
    c: usize,
    x: Buf, xn: Buf, tmp: Buf, tmp2: Buf, mlp: Buf, m1: Buf, m2: Buf, rt: Buf, mi: Buf, moe: Buf,
    q: Buf, q2: Buf, ao: Buf, k: Buf, k2: Buf, v: Buf, v2: Buf, part: Buf,
    g: Buf, u: Buf, logits_r: Buf, ids: Buf, wts: Buf, ge: Buf, ye: Buf,
    /// The decode routing's own arrays (`moe_route`): slot and weighted slot of every (token, expert) pair
    slots: Buf, wh: Buf,
    /// i32 [first position, 0], and [position, 0] a token for the decode attention
    step: Buf, steps: Buf,
    /// i32 [first position relative to the first key a sliding-window layer reads, 0]
    step_rel: Buf,
    /// i32 [cache row of the chunk's first token, 0] for a compacted sliding-window layer's K/V store
    step_kv: Buf,
    /// i32: slot -> token (xrow), then token * k + j -> slot (inv)
    ints: Buf,
    tiles: Buf,
    /// `STAGE_GROUPS` sections of `sec` bytes: `STAGE` gate_up slots of `gub` bytes, then `STAGE` down slots of `db`.
    staging: Buf,
    gub: usize, db: usize, sec: usize,
    /// Experts staged since the last `prefill` began, for the PROF line.
    staged: std::cell::Cell<usize>,
}

impl Pf {
    /// `gub`, `db`: the largest gate_up and down matrix of one expert, in bytes (0 without routed experts).
    pub(super) fn new(be: &dyn Backend, m: &Gemma4Model, c: usize, gub: usize, db: usize) -> Result<Pf> {
        let cfg = &m.cfg;
        let (n, nh, k) = (cfg.n_embd, cfg.n_head, cfg.n_used.max(1));
        let hd_max = cfg.hd_swa.max(cfg.hd_full);
        let kvw = (0..cfg.n_layer).map(|il| cfg.n_kv[il] * cfg.hd(il)).max().unwrap();
        let nff = cfg.n_ff.iter().copied().max().unwrap();
        let nf = cfg.n_ff_exp.max(1);
        let z = |len: usize| be.zeros::<f32>(len);
        let n_tiles = 2 * (c * k / GEMM_BM + cfg.n_expert.max(1));
        let sec = STAGE * (gub + db);
        Ok(Pf {
            c,
            x: z(c * n)?, xn: z(c * n)?, tmp: z(c * n)?, tmp2: z(c * n)?, mlp: z(c * n)?, m1: z(c * n)?, m2: z(c * n)?,
            rt: z(c * n)?, mi: z(c * n)?, moe: z(c * n)?,
            q: z(c * nh * hd_max)?, q2: z(c * nh * hd_max)?, ao: z(c * nh * hd_max)?,
            k: z(c * kvw)?, k2: z(c * kvw)?, v: z(c * kvw)?, v2: z(c * kvw)?,
            part: z(c.min(ATT_ROWS) * nh * ATT_SPLITS * crate::backend::att_splits1_mult() * (hd_max + 2))?,
            g: z(c * nff)?, u: z(c * nff)?, logits_r: z(c * cfg.n_expert.max(1))?,
            ids: be.zeros::<i32>(c * k)?, wts: z(c * k)?, ge: z(c * k * 2 * nf)?, ye: z(c * k * n)?,
            slots: be.zeros::<i32>(c * k)?, wh: z(c * k)?,
            step: be.zeros::<i32>(2)?, steps: be.zeros::<i32>(2 * c)?, step_rel: be.zeros::<i32>(2)?, step_kv: be.zeros::<i32>(2)?,
            ints: be.zeros::<i32>(2 * c * k)?, tiles: be.zeros::<u64>(2 * n_tiles)?,
            staging: be.zeros::<u8>((STAGE_GROUPS * sec).max(16))?,
            gub, db, sec,
            staged: Default::default(),
        })
    }

    pub(super) fn bytes(&self) -> usize {
        [&self.x, &self.xn, &self.tmp, &self.tmp2, &self.mlp, &self.m1, &self.m2, &self.rt, &self.mi, &self.moe, &self.q, &self.q2,
         &self.ao, &self.k, &self.k2, &self.v, &self.v2, &self.part, &self.g, &self.u, &self.logits_r, &self.ids, &self.wts,
         &self.ge, &self.ye, &self.slots, &self.wh, &self.step, &self.steps, &self.step_rel, &self.step_kv, &self.ints, &self.tiles, &self.staging].iter().map(|b| b.len()).sum()
    }
}

impl GpuG4 {
    /// The `nt` prompt tokens of `slot` at positions `p0..` through every layer, `chunk` (at most the scratch's) at a
    /// time, their K/V into the slot's cache; no logits. `rows(a..b)`: the input rows (scaled embeddings) of tokens
    /// a..b of the `nt`.
    pub fn prefill(&mut self, m: &Gemma4Model, slot: usize, nt: usize, p0: usize, chunk: usize, rows: &dyn Fn(std::ops::Range<usize>) -> Vec<f32>) -> Result<()> {
        ensure!(slot < self.kv_slots, "resident prefill: slot {slot} has no K/V cache (call ensure_slots)");
        ensure!(p0 + nt <= self.ctx, "resident prefill: positions up to {} are past the {} reserved for the K/V cache", p0 + nt, self.ctx);
        if nt == 0 { return Ok(()); }
        let pf = self.pf.as_ref().context("resident prefill: no prefill scratch (STRATA_G4_CHUNK=1 at the load)")?;
        let c = chunk.min(pf.c).max(1);
        pf.staged.set(0);
        for a in (0..nt).step_by(c) {
            let b = (a + c).min(nt);
            {
                let Self { drop, layers, be, swa_compact, swa_cap, .. } = self;
                Self::compact_swa_parts(drop, slot, layers, be.as_ref(), *swa_compact, *swa_cap, p0 + a, b - a, m.cfg.window)?;
            }
            self.prefill_chunk(m, slot, pf, &rows(a..b), p0 + a, b - a)?;
            // the next chunk's host copies overwrite the inputs of this one
            self.be.sync()?;
            crate::term::prefilled(b - a);
        }
        if std::env::var_os("STRATA_G4_PROF").is_some() {
            crate::say!("PROF prefill staged {} experts in {} chunks of {c}", pf.staged.get(), nt.div_ceil(c));
        }
        // R3: the K/V mirror takes the rows this prefill wrote (the last token goes through `step`, not here).
        self.sync_kv_mirror(m, slot, p0, p0 + nt)?;
        Ok(())
    }

    fn prefill_chunk(&self, m: &Gemma4Model, slot: usize, pf: &Pf, xin: &[f32], p0: usize, t: usize) -> Result<()> {
        let cfg = &m.cfg;
        let (n, eps, nh) = (cfg.n_embd, cfg.eps, cfg.n_head);
        let be = self.be.as_ref();
        be.put(&[p0 as i32, 0], &pf.step, 0)?;
        be.put(&(0..t).flat_map(|i| [(p0 + i) as i32, 0]).collect::<Vec<_>>(), &pf.steps, 0)?;
        // A sliding-window layer reads only the keys from the window of the chunk's first query on. The start is rounded
        // down to a multiple of `SWA_KEY_STEP` so the kernel's key tiles and sums line up with those of a read from row 0;
        // `drop` is a multiple of the same step and at most the window start, so it is at most `k_lo`.
        let k_lo = (p0 + 1).saturating_sub(cfg.window) / SWA_KEY_STEP * SWA_KEY_STEP;
        ensure!(k_lo >= self.drop[slot], "SWA prefill: key {k_lo} is before the {} dropped rows", self.drop[slot]);
        be.put(&[(p0 - k_lo) as i32, 0], &pf.step_rel, 0)?;
        be.put(&[(p0 - self.drop[slot]) as i32, 0], &pf.step_kv, 0)?;
        be.put(xin, &pf.x, 0)?;
        let rot = m.rope_freqs.iter().take_while(|&&f| f == 1.0).count();
        let a = |b: &Buf| b.addr();
        let step = a(&pf.step);
        let step_rel = a(&pf.step_rel);
        let step_kv = a(&pf.step_kv);
        let dump = std::env::var_os("STRATA_G4_DUMP").is_some();
        let tr = |name: &str, il: usize, b: &Buf, w: usize| -> Result<()> {
            if dump { be.sync()?; m.tr(name, il as i32, &be.get::<f32>(b, 0, t * w)?); }
            Ok(())
        };
        for il in 0..self.n_run {
            let l: &GLayer = &self.layers[il];
            let (nkv, hd, swa) = (cfg.n_kv[il], cfg.hd(il), cfg.swa[il]);
            let (base, hi) = if swa { (cfg.base_swa, hd / 2) } else { (cfg.base_full, rot) };
            let kvw = nkv * hd;
            // attention
            be.rms_norm(a(&pf.x), n, a(&l.attn_norm), a(&pf.xn), n, n, t, eps)?;
            dense(be, &l.wq, t, a(&pf.xn), n, a(&pf.q), nh * hd, 0)?;
            dense(be, &l.wk, t, a(&pf.xn), n, a(&pf.k), kvw, SAME_X)?;
            match &l.wv {
                Some(wv) => dense(be, wv, t, a(&pf.xn), n, a(&pf.v), kvw, SAME_X)?,
                None => be.dtod(&pf.k, 0, &pf.v, 0, 4 * t * kvw)?,
            }
            be.rms_norm(a(&pf.q), hd, a(&l.q_norm), a(&pf.q2), hd, hd, t * nh, eps)?;
            be.rms_norm(a(&pf.k), hd, a(&l.k_norm), a(&pf.k2), hd, hd, t * nkv, eps)?;
            be.rms_norm(a(&pf.v), hd, a(&self.ones), a(&pf.v2), hd, hd, t * nkv, eps)?;
            be.rope_pairs(a(&pf.q2), hd, t * nh, nh, hd, step, base, 0, hi)?;
            be.rope_pairs(a(&pf.k2), hd, t * nkv, nkv, hd, step, base, 0, hi)?;
            if swa {
                // A compacted sliding cache stores at row p - drop and reads from row k_lo - drop; k_lo is at or past
                // drop (the compaction planner keeps it so), so the rows before the window are never loaded.
                let compacted = self.swa_compact;
                be.kv_store(a(&pf.k2), a(&pf.v2), a(&l.kc[slot]), a(&l.vc[slot]), kvw, t, if compacted { step_kv } else { step }, hd)?;
                let off = k_lo - self.drop[slot];
                let krow = be.kv_words(nkv * hd, hd) * 2;
                let vrow = be.kv_words_v(nkv * hd, hd) * 2;
                be.attn_prefill_m(a(&pf.q2), a(&l.kc[slot]) + (off * krow) as u64, a(&l.vc[slot]) + (off * vrow) as u64,
                                  0, a(&pf.ao), step_rel, t, nh, nkv, hd, 1.0, 0, 0, 0, cfg.window)?;
            } else {
                be.kv_store(a(&pf.k2), a(&pf.v2), a(&l.kc[slot]), a(&l.vc[slot]), kvw, t, step, hd)?;
                if prefill_tile512() && be.attn_prefill_hd_ok(hd) {
                    // The chunk's rows are consecutive positions, so the tiled kernel's pos0 + row addresses them
                    // from the chunk's step; win = 0, the full causal scan the fallback loop runs per 32-row run.
                    be.attn_prefill_m(a(&pf.q2), a(&l.kc[slot]), a(&l.vc[slot]), 0, a(&pf.ao), step, t, nh, nkv, hd, 1.0, 0, 0, 0, 0)?;
                } else {
                    for s in (0..t).step_by(ATT_ROWS) {
                        let (o, r) = ((4 * s * nh * hd) as u64, ATT_ROWS.min(t - s));
                        be.attn_decode_gq(a(&pf.q2) + o, a(&l.kc[slot]), a(&l.vc[slot]), 0, a(&pf.ao) + o, a(&pf.part), a(&pf.steps) + 8 * s as u64,
                                          nh, nkv, hd, 1.0, att_gqa_min(), r, 0, 0)?;
                    }
                }
            }
            dense(be, &l.wo, t, a(&pf.ao), nh * hd, a(&pf.tmp), n, 0)?;
            be.rms_norm(a(&pf.tmp), n, a(&l.post_attn_norm), a(&pf.tmp2), n, n, t, eps)?;
            be.add(a(&pf.x), a(&pf.tmp2), t * n)?;
            tr("attn_out", il, &pf.x, n)?;
            // dense FFN
            let nff = cfg.n_ff[il];
            be.rms_norm(a(&pf.x), n, a(&l.ffn_norm), a(&pf.xn), n, n, t, eps)?;
            dense(be, &l.gate, t, a(&pf.xn), n, a(&pf.g), nff, 0)?;
            dense(be, &l.up, t, a(&pf.xn), n, a(&pf.u), nff, SAME_X)?;
            be.geglu(a(&pf.g), nff, a(&pf.u), nff, nff, t)?;
            dense(be, &l.down, t, a(&pf.g), nff, a(&pf.mlp), n, 0)?;
            match &l.moe {
                None => be.rms_norm(a(&pf.mlp), n, a(&l.post_ffw_norm), a(&pf.tmp2), n, n, t, eps)?,
                Some(mo) => {
                    be.rms_norm(a(&pf.mlp), n, a(&mo.post_ffw_norm_1), a(&pf.m1), n, n, t, eps)?;
                    self.experts(m, pf, il, mo, t)?;
                    be.rms_norm(a(&pf.moe), n, a(&mo.post_ffw_norm_2), a(&pf.m2), n, n, t, eps)?;
                    tr("ffn_mlp", il, &pf.m1, n)?;
                    tr("ffn_moe", il, &pf.m2, n)?;
                    be.add(a(&pf.m1), a(&pf.m2), t * n)?;
                    be.rms_norm(a(&pf.m1), n, a(&l.post_ffw_norm), a(&pf.tmp2), n, n, t, eps)?;
                }
            }
            be.add_scale(a(&pf.x), a(&pf.tmp2), t * n, m.layers[il].out_scale)?;
            tr("l_out", il, &pf.x, n)?;
            // amdgpu resets the GPU when one submission runs past 10 s
            be.kick()?;
        }
        Ok(())
    }

    /// The routed experts of layer `il` for the chunk's `t` rows of `pf.x`: their weighted sum (before
    /// post_ffw_norm_2) into `pf.moe`. As the Qwen prefill: route on the card, read the ids back, sort the (token,
    /// slot) pairs by expert, and run grouped GEMMs over tile lists. The experts in a pool slot are read there; the
    /// others are copied into `pf.staging`, `STAGE` at a time, each group's copy beside the GEMMs of the groups before
    /// it (Qwen's step loop). Their rows come after the resident experts' rows, a group's rows one range, so the
    /// in-place `geglu` of a group touches only its own rows.
    fn experts(&self, m: &Gemma4Model, pf: &Pf, il: usize, mo: &GMoe, t: usize) -> Result<()> {
        let cfg = &m.cfg;
        let (n, eps, ne, k, nf) = (cfg.n_embd, cfg.eps, cfg.n_expert, cfg.n_used, cfg.n_ff_exp);
        let be = self.be.as_ref();
        let a = |b: &Buf| b.addr();
        be.rms_norm(a(&pf.x), n, a(&mo.router_w), a(&pf.rt), n, n, t, eps)?;
        dense(be, &mo.router, t, a(&pf.rt), n, a(&pf.logits_r), ne, 0)?;
        if std::env::var_os("STRATA_G4_DUMP").is_some() {
            be.sync()?;
            m.tr("ffn_moe_logits", il as i32, &be.get::<f32>(&pf.logits_r, 0, t * ne)?);
        }
        be.router_topk(a(&pf.logits_r), ne, k, 0.0, a(&pf.ids), a(&pf.wts), t, false)?;
        be.gather_mul(a(&pf.wts), a(&pf.ids), a(&mo.down_scale), t * k)?;
        be.rms_norm(a(&pf.x), n, a(&mo.pre_ffw_norm_2), a(&pf.mi), n, n, t, eps)?;
        let ids = be.get::<i32>(&pf.ids, 0, t * k)?;
        if let Some(&bad) = ids.iter().find(|&&e| e < 0 || e as usize >= ne) {
            anyhow::bail!("resident prefill: router gave expert id {bad} at layer {il}");
        }
        let cache = self.cache.as_ref().context("expert layer without slots")?;
        let lx = cache.layer(il).context("expert layer without slots")?;
        let mut cnt = vec![0usize; ne];
        for &e in &ids { cnt[e as usize] += 1; }
        let (res, missed): (Vec<usize>, Vec<usize>) = (0..ne).filter(|&e| cnt[e] > 0).partition(|&e| cache.slot(il, e) >= 0);
        // slot s holds token xrow[s]; inv maps t * k + j to its slot
        let mut start = vec![0usize; ne];
        let mut at = 0;
        for &e in res.iter().chain(&missed) { start[e] = at; at += cnt[e]; }
        let mut fill = start.clone();
        let (mut xrow, mut inv) = (vec![0i32; t * k], vec![0i32; t * k]);
        for (i, &e) in ids.iter().enumerate() {
            let s = &mut fill[e as usize];
            xrow[*s] = (i / k) as i32;
            inv[i] = *s as i32;
            *s += 1;
        }
        be.put(&xrow, &pf.ints, 0)?;
        be.put(&inv, &pf.ints, t * k)?;
        let host = self.src.layers[il].as_ref().context("expert layer without host tensors")?;
        let (gub, db) = (host.gate_up.expert_host(0, ne).data.len(), host.down.expert_host(0, ne).data.len());
        ensure!(gub <= pf.gub && db <= pf.db, "resident prefill: layer {il} experts are larger than a staging slot");
        let [(wg, sg), _, (wd, sd)] = cache.mat_addrs(lx);
        let [mg, _, md] = lx.mats;
        let slot = |e: usize| { let s = cache.slot(il, e) as usize; (e, [wg + (s * sg) as u64, wd + (s * sd) as u64]) };
        let groups: Vec<&[usize]> = missed.chunks(STAGE).collect();
        // group j in section j % STAGE_GROUPS: its gate_up rows, then its down rows, a staging slot each
        let sec = |j: usize| a(&pf.staging) + (j % STAGE_GROUPS * pf.sec) as u64;
        let staged = |j: usize| groups[j].iter().enumerate()
            .map(|(i, &e)| (e, [sec(j) + (i * gub) as u64, sec(j) + (STAGE * pf.gub + i * db) as u64])).collect::<Vec<_>>();
        // The resident experts split into one part per staged group, of about equal rows, so the copies run beside
        // them: step s runs group s - 2 and part s beside the copy of group s, into the section group s - 3 used.
        let ns = if be.beside_overlaps() { groups.len().max(1) } else { 1 };
        let total = res.iter().map(|&e| cnt[e]).sum::<usize>().max(1);
        let mut parts = vec![Vec::new(); ns];
        let mut acc = 0;
        for &e in &res {
            parts[(acc * ns / total).min(ns - 1)].push(slot(e));
            acc += cnt[e];
        }
        let mut parts = parts.into_iter();
        // per step: its units (experts with their gate_up and down addresses, one row range each)
        let steps: Vec<Vec<Vec<(usize, [u64; 2])>>> = (0..groups.len() + 2)
            .map(|s| parts.next().into_iter().chain(s.checked_sub(2).filter(|&j| j < groups.len()).map(staged)).filter(|u| !u.is_empty()).collect())
            .collect();
        // per step: (first tile, tiles) of its gate_up, then per unit (first tile, tiles, rows lo..hi) of its down
        let mut tiles = Vec::new();
        let push = |tiles: &mut Vec<u64>, unit: &[(usize, [u64; 2])], mi: usize, base: usize| {
            for &(e, w) in unit {
                for m0 in (start[e]..start[e] + cnt[e]).step_by(GEMM_BM) {
                    tiles.extend([w[mi], (m0 - base) as u64 | (GEMM_BM.min(start[e] + cnt[e] - m0) as u64) << 32]);
                }
            }
        };
        let mut spans = Vec::new();
        for units in &steps {
            let g0 = tiles.len() / 2;
            for u in units { push(&mut tiles, u, 0, 0); }
            let gu = (g0, tiles.len() / 2 - g0);
            let downs: Vec<_> = units.iter().map(|u| {
                let (lo, hi) = (start[u[0].0], start[u[u.len() - 1].0] + cnt[u[u.len() - 1].0]);
                let d0 = tiles.len() / 2;
                push(&mut tiles, u, 1, lo);
                (d0, tiles.len() / 2 - d0, lo, hi)
            }).collect();
            spans.push((gu, downs));
        }
        ensure!(8 * tiles.len() <= pf.tiles.len(), "resident prefill: tile list overflow");
        be.put(&tiles, &pf.tiles, 0)?;
        let tp = |i: usize| a(&pf.tiles) + 16 * i as u64;
        let (xrow_d, inv_d) = (a(&pf.ints), a(&pf.ints) + 4 * (t * k) as u64);
        let copy = |j: usize| -> Result<()> {
            let mut i = 0;
            for run in groups[j].chunk_by(|a, b| *b == a + 1) {
                let (e, r) = (run[0], run.len());
                be.htod(&host.gate_up.data[e * gub..(e + r) * gub], &pf.staging, j % STAGE_GROUPS * pf.sec + i * gub)?;
                be.htod(&host.down.data[e * db..(e + r) * db], &pf.staging, j % STAGE_GROUPS * pf.sec + STAGE * pf.gub + i * db)?;
                i += r;
            }
            Ok(())
        };
        for (s, (gu, downs)) in spans.iter().enumerate() {
            let mut step = || -> Result<()> {
                // rows [gate; up] of 2 nf a slot; geglu leaves the activation in the gate half, which down reads
                if gu.1 > 0 {
                    be.gemm_grouped(mg.ty, 2 * nf, mg.cols, tp(gu.0), &tiles[2 * gu.0..2 * (gu.0 + gu.1)], a(&pf.mi), n, t, xrow_d, a(&pf.ge), 2 * nf, 0)?;
                }
                for &(d0, dn, lo, hi) in downs {
                    let ge = a(&pf.ge) + (4 * lo * 2 * nf) as u64;
                    be.geglu(ge, 2 * nf, ge + 4 * nf as u64, 2 * nf, nf, hi - lo)?;
                    be.gemm_grouped(md.ty, md.rows, md.cols, tp(d0), &tiles[2 * d0..2 * (d0 + dn)], ge, 2 * nf, hi - lo, 0, a(&pf.ye) + (4 * lo * n) as u64, n, 0)?;
                }
                if s < groups.len() { copy(s)?; }
                Ok(())
            };
            if groups.is_empty() { step()?; } else { be.beside(&mut step)?; }
        }
        if !groups.is_empty() {
            be.beside_join()?;
            pf.staged.set(pf.staged.get() + missed.len());
        }
        be.memset(&pf.moe)?;
        be.moe_combine_seq(a(&pf.moe), a(&pf.ye), a(&pf.wts), inv_d, k, 0, 0, n, t)
    }

    /// Whether the routed experts of a batched step can run entirely on the card: every expert in a slot, so nothing
    /// can miss, and the backend takes `mb = 0` (no mailbox traffic, no CPU worker to answer a miss). Then
    /// `experts_resident` replaces `experts`, which reads the ids back to the host and stages the rest.
    fn experts_resident_ok(&self) -> bool {
        self.cache.as_ref().is_some_and(|c| c.fully_resident()) && self.be.as_ref().moe_mailbox_optional()
    }

    /// The routed experts of layer `il` for the `t` rows of `pf.x`, entirely on the card: the one-token decode path's
    /// route and GEMVs (`gpu.rs::step`) run for the whole batch, so no ids come back to the host and nothing is
    /// staged. Slot `j` of the `t * k` pairs takes x row `j / k`, so the tokens share one read of each expert.
    fn experts_resident(&self, m: &Gemma4Model, pf: &Pf, il: usize, mo: &GMoe, t: usize) -> Result<()> {
        let cfg = &m.cfg;
        let (n, eps, ne, k, nf) = (cfg.n_embd, cfg.eps, cfg.n_expert, cfg.n_used, cfg.n_ff_exp);
        let be = self.be.as_ref();
        let a = |b: &Buf| b.addr();
        be.rms_norm(a(&pf.x), n, a(&mo.router_w), a(&pf.rt), n, n, t, eps)?;
        dense(be, &mo.router, t, a(&pf.rt), n, a(&pf.logits_r), ne, 0)?;
        be.rms_norm(a(&pf.x), n, a(&mo.pre_ffw_norm_2), a(&pf.mi), n, n, t, eps)?;
        let cache = self.cache.as_ref().context("expert layer without slots")?;
        let lx = cache.layer(il).context("expert layer without slots")?;
        // `pf.steps` stands in for the one-token path's `step`: its word 1 is the mailbox sequence, unused at `mb = 0`.
        let step = a(&pf.steps);
        be.moe_route(a(&pf.logits_r), ne, k, 0.0, lx.table_dev.addr(), a(&pf.ids), a(&pf.wts), a(&pf.slots), a(&pf.wh),
                     a(&pf.mi), 0, n, 0, step, t, 0, false, 0, 0)?;
        // The weights of the chosen experts times their down scale (the route's own `wh`, zero on a miss)
        be.gather_mul(a(&pf.wh), a(&pf.ids), a(&mo.down_scale), t * k)?;
        let [(wg, sg), _, (wd, sd)] = cache.mat_addrs(lx);
        let [mg, _, md] = lx.mats;
        // gate and up of the `t * k` slots in one GEMV each, the activation in the gate half, then the down and the
        // weighted sum into `pf.moe`
        be.moe_gemv(mg.ty, 2 * nf, mg.cols, wg, sg, a(&pf.slots), t * k, a(&pf.mi), n, k, a(&pf.ge), None, 0)?;
        be.geglu(a(&pf.ge), 2 * nf, a(&pf.ge) + 4 * nf as u64, 2 * nf, nf, t * k)?;
        be.moe_gemv(md.ty, md.rows, md.cols, wd, sd, a(&pf.slots), t * k, a(&pf.ge), 2 * nf, 1, a(&pf.ye), None, 0)?;
        be.memset(&pf.moe)?;
        be.moe_combine(a(&pf.moe), a(&pf.ye), a(&pf.wh), k, 0, 0, 0, 0, step, a(&pf.slots), n, t)
    }

    /// One batched decode step: `rows[t] = (slot, position)` is where each of the `t` tokens goes (a slot's rows are
    /// consecutive, increasing positions from the slot's length — the MTP verify's `[next, draft]` sit side by side,
    /// so a draft's attention reads the `next` row the same pass wrote). `x` is the `t` scaled embeddings, back to
    /// back. The weights, the FFN and the routed experts run once for the whole batch; every row's rope, K/V store and
    /// attention run at the row's own position into the row's slot's cache. Returns the softcapped logits and the
    /// post-final-norm hidden of every row, in row order. Needs the prefill scratch (`STRATA_G4_CHUNK` > 1); `t` is at
    /// most its chunk. With every expert in a slot the routed experts run the one-token path's on-card route and GEMVs
    /// (`experts_resident`); otherwise the expert staging of `experts` replaces the one-token path's CPU worker
    /// mailbox: the same experts, the same weights, read through the staging area instead.
    pub fn step_rows(&mut self, m: &Gemma4Model, rows: &[(usize, usize)], x: &[f32]) -> Result<(Vec<Vec<f32>>, Vec<Vec<f32>>)> {
        let t = rows.len();
        ensure!(!rows.is_empty(), "step_rows: no rows");
        for &(slot, pos) in rows {
            ensure!(slot < self.kv_slots, "step_rows: slot {slot} has no K/V cache (call ensure_slots)");
            ensure!(pos < self.ctx, "step_rows: position {pos} is past the {} reserved for the K/V cache", self.ctx);
        }
        // Once, before the pass: every slot's sliding-window caches make room for the rows they take this pass.
        let mut i = 0;
        while i < t {
            let (slot, p0) = rows[i];
            let mut j = i + 1;
            while j < t && rows[j].0 == slot { j += 1; }
            self.compact_swa(slot, p0, j - i, m.cfg.window)?;
            i = j;
        }
        let pf = self.pf.as_ref().context("step_rows: batched decode needs the prefill scratch (STRATA_G4_CHUNK > 1)")?;
        ensure!(t <= pf.c, "step_rows: {t} rows exceed the prefill scratch's {} rows", pf.c);
        ensure!(std::env::var_os("STRATA_G4_DUMP").is_none(), "step_rows: STRATA_G4_DUMP traces the one-token path");
        // Every expert in a slot: the batch runs the one-token path's on-card route and GEMVs instead of reading the
        // ids back and staging (see `experts_resident`).
        let resident = self.experts_resident_ok();
        let cfg = &m.cfg;
        let (n, eps, nh) = (cfg.n_embd, cfg.eps, cfg.n_head);
        let be = self.be.as_ref();
        let a = |b: &Buf| b.addr();
        // The per-row positions for the rope and the decode attention (the first half of `pf.steps`), and the per-row
        // cache rows for the compacted sliding-window layers' K/V stores (the second half).
        let steps: Vec<i32> = rows.iter().flat_map(|&(_, p)| [p as i32, 0]).collect();
        let ksteps: Vec<i32> = rows.iter().map(|&(slot, p)| (p - self.drop[slot]) as i32).flat_map(|p| [p, 0]).collect();
        be.put(&steps, &pf.steps, 0)?;
        be.put(&ksteps, &pf.steps, pf.c)?;
        be.put(x, &pf.x, 0)?;
        let rot = m.rope_freqs.iter().take_while(|&&f| f == 1.0).count();
        let gm = att_gqa_min() as usize;
        let step = a(&pf.steps);
        let step_kv = a(&pf.steps) + 4 * pf.c as u64;
        let need = t * cfg.n_vocab;
        if self.dl.as_ref().map_or(true, |b| b.len() < need * 4) { self.dl = Some(be.zeros::<f32>(need)?); }
        let dl_addr = self.dl.as_ref().context("step_rows: the logits buffer")?.addr();
        // WS5.2 (experimental): graph replay of the steady-state decode dispatch sequence.
        // Safe only when: env on, resident experts (no CPU readback in experts()), stable GQA regime
        // (pos past att_gqa_min so gq is constant), and no STRATA_G4_DUMP. Step positions are indirect
        // (read by shaders from pf.steps buffer), so replay with updated step/x buffers is valid.
        let steady_gq = rows.iter().all(|&(_, pos)| pos + 1 >= gm);
        let graph_decode = std::env::var_os("STRATA_G4_GRAPH_DECODE").is_some() && resident && steady_gq;
        let graph_key = if graph_decode {
            let mut k: u64 = 0x4734_4443_0000_0001; // "G4DC" v1
            k ^= (t as u64).wrapping_mul(0x9E3779B97F4A7C15);
            for &(slot, _) in rows { k ^= ((slot as u64) + 1).wrapping_mul(0xBF58476D1CE4E5B9); k = k.rotate_left(17); }
            Some(k)
        } else { None };
        let mut body = |kick: bool| -> Result<()> {
        for il in 0..self.n_run {
            let l = &self.layers[il];
            let (nkv, hd, swa) = (cfg.n_kv[il], cfg.hd(il), cfg.swa[il]);
            let (base, hi) = if swa { (cfg.base_swa, hd / 2) } else { (cfg.base_full, rot) };
            let kvw = nkv * hd;
            // attention: the projections run once for the batch, the rope, the K/V store and the attention per slot's run of rows
            be.rms_norm(a(&pf.x), n, a(&l.attn_norm), a(&pf.xn), n, n, t, eps)?;
            dense(be, &l.wq, t, a(&pf.xn), n, a(&pf.q), nh * hd, 0)?;
            dense(be, &l.wk, t, a(&pf.xn), n, a(&pf.k), kvw, SAME_X)?;
            match &l.wv {
                Some(wv) => dense(be, wv, t, a(&pf.xn), n, a(&pf.v), kvw, SAME_X)?,
                None => be.dtod(&pf.k, 0, &pf.v, 0, 4 * t * kvw)?,
            };
            be.rms_norm(a(&pf.q), hd, a(&l.q_norm), a(&pf.q2), hd, hd, t * nh, eps)?;
            be.rms_norm(a(&pf.k), hd, a(&l.k_norm), a(&pf.k2), hd, hd, t * nkv, eps)?;
            be.rms_norm(a(&pf.v), hd, a(&self.ones), a(&pf.v2), hd, hd, t * nkv, eps)?;
            let compacted = swa && self.swa_compact;
            let win = if swa { cfg.window } else { 0 };
            // The rope, the K/V store and the attention run per slot's run of rows, not per row: a run's positions
            // are consecutive increasing, so rope_pairs and kv_store take the whole run in one dispatch each, and
            // the decode attention takes it with one query row per token (the step buffer carries each row's
            // position, and a compacted layer's cache row; the kernel picks the GQA regime per row). The stores all
            // precede the attention, so a draft row reads the `next` row's K/V the same pass wrote, and no row reads
            // past its own position. A run past ATT_ROWS splits its attention only for the partials' room.
            let (astep, qstride, kstride) = (if compacted { step_kv } else { step }, 4 * (nh * hd) as u64, 4 * kvw as u64);
            let mut i = 0;
            while i < t {
                let (slot, _) = rows[i];
                let mut j = i + 1;
                while j < t && rows[j].0 == slot { j += 1; }
                let (len, rope) = (j - i, step + 8 * i as u64);
                be.rope_pairs(a(&pf.q2) + i as u64 * qstride, hd, len * nh, nh, hd, rope, base, 0, hi)?;
                be.rope_pairs(a(&pf.k2) + i as u64 * kstride, hd, len * nkv, nkv, hd, rope, base, 0, hi)?;
                let store = astep + 8 * i as u64;
                be.kv_store(a(&pf.k2) + i as u64 * kstride, a(&pf.v2) + i as u64 * kstride, a(&l.kc[slot]), a(&l.vc[slot]), kvw, len, store, hd)?;
                for s in (i..j).step_by(ATT_ROWS) {
                    // as the one-token path: the grouped GQA regime only once the cache holds `att_gqa_min` rows;
                    // a run straddling the threshold runs both kernels, each picking its rows by position
                    let (r, pos) = (ATT_ROWS.min(j - s), rows[s].1);
                    let gq = if pos + r < gm { i32::MAX } else if pos + 1 >= gm { 0 } else { gm as i32 };
                    let qo = s as u64 * qstride;
                    be.attn_decode_gq(a(&pf.q2) + qo, a(&l.kc[slot]), a(&l.vc[slot]), 0, a(&pf.ao) + qo, a(&pf.part), astep + 8 * s as u64, nh, nkv, hd, 1.0, gq, r, 0, win)?;
                }
                i = j;
            }
            dense(be, &l.wo, t, a(&pf.ao), nh * hd, a(&pf.tmp), n, 0)?;
            be.rms_norm(a(&pf.tmp), n, a(&l.post_attn_norm), a(&pf.tmp2), n, n, t, eps)?;
            be.add(a(&pf.x), a(&pf.tmp2), t * n)?;
            // dense FFN
            let nff = cfg.n_ff[il];
            be.rms_norm(a(&pf.x), n, a(&l.ffn_norm), a(&pf.xn), n, n, t, eps)?;
            dense(be, &l.gate, t, a(&pf.xn), n, a(&pf.g), nff, 0)?;
            dense(be, &l.up, t, a(&pf.xn), n, a(&pf.u), nff, SAME_X)?;
            be.geglu(a(&pf.g), nff, a(&pf.u), nff, nff, t)?;
            dense(be, &l.down, t, a(&pf.g), nff, a(&pf.mlp), n, 0)?;
            match &l.moe {
                None => be.rms_norm(a(&pf.mlp), n, a(&l.post_ffw_norm), a(&pf.tmp2), n, n, t, eps)?,
                Some(mo) => {
                    be.rms_norm(a(&pf.mlp), n, a(&mo.post_ffw_norm_1), a(&pf.m1), n, n, t, eps)?;
                    if resident { self.experts_resident(m, pf, il, mo, t)? } else { self.experts(m, pf, il, mo, t)? }
                    be.rms_norm(a(&pf.moe), n, a(&mo.post_ffw_norm_2), a(&pf.m2), n, n, t, eps)?;
                    be.add(a(&pf.m1), a(&pf.m2), t * n)?;
                    be.rms_norm(a(&pf.m1), n, a(&l.post_ffw_norm), a(&pf.tmp2), n, n, t, eps)?;
                }
            }
            be.add_scale(a(&pf.x), a(&pf.tmp2), t * n, m.layers[il].out_scale)?;
            // amdgpu resets the GPU when one submission runs past 10 s
            if kick { be.kick()?; }
        }
        // The post-final-norm hidden of every row, then the logits: the output matrix read once for the whole batch.
        be.rms_norm(a(&pf.x), n, a(&self.out_norm), a(&pf.xn), n, n, t, eps)?;
        if t <= crate::cpu_worker::TMAX {
            be.gemvq(&self.out, a(&pf.xn), n, 0, dl_addr, cfg.n_vocab, t)?;
        } else {
            be.gemm_dense(&self.out, t, a(&pf.xn), n, dl_addr, cfg.n_vocab, 0)?;
        }
        if cfg.softcap > 0.0 { be.softcap(dl_addr, need, cfg.softcap)?; }
        Ok(())
        };
        if let Some(key) = graph_key {
            be.graph(key, &mut || body(false))?;
        } else {
            body(true)?;
        }
        be.sync()?;
        let hidden = be.get::<f32>(&pf.xn, 0, t * n)?;
        let logits = be.get::<f32>(self.dl.as_ref().context("step_rows: the logits buffer")?, 0, need)?;
        // R3: the K/V mirror takes the rows this pass wrote, per slot (a slot's rows are consecutive, positions
        // consecutive increasing; the verify's two rows included — a rejected one rolls the mirror back).
        let mut i = 0;
        while i < t {
            let (slot0, p0) = rows[i];
            let mut j = i + 1;
            while j < t && rows[j].0 == slot0 { j += 1; }
            self.sync_kv_mirror(m, slot0, p0, p0 + (j - i))?;
            i = j;
        }
        self.tokens += t;
        Ok((logits.chunks_exact(cfg.n_vocab).map(|r| r.to_vec()).collect(), hidden.chunks_exact(n).map(|r| r.to_vec()).collect()))
    }
}
