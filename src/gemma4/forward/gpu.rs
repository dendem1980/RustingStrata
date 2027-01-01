//! Resident decode for Gemma 4 (`STRATA_G4_RESIDENT=1`): one token is a chain of `Backend` ops on the card, with a
//! single readback of the logits. The host forward in `../forward.rs` stays the reference. The routed experts live in
//! Qwen's slot pool (`expert_cache`), as many as fit beside the other weights; the ones that do not are computed by
//! the CPU worker of `cpu_worker` from the mapped file while the card runs the resident ones, and `moe_combine` adds
//! its answer. A prompt goes through `gpu_prefill.rs` in chunks. Limits: no PLE or shared-KV layers (the E models);
//! the K/V cache is f16, full-attention layers hold `--ctx` rows and sliding-window layers a bounded ring
//! (`STRATA_G4_LAYERS=N` runs only the first N layers).
use super::{Gemma4Config, Gemma4Model, Layer};
use crate::backend::{Backend, Buf, GpuTensor, att_gqa_min};
use crate::cpu_worker::{CpuWorker, HostExperts};
use crate::deepseek::mat::Mat;
use crate::expert_cache::{ExpertCache, ExpertSource};
use crate::weights::Tensor;
use anyhow::{Context, Result, ensure};

#[path = "gpu_prefill.rs"]
mod prefill;

/// The GPU MTP drafter (option B, `--mtp-model` on a resident decode): a child module so it reaches the upload
/// helpers and the decode's scratch, and its own file keeps `gpu.rs` at the size of the target's own decode.
#[path = "gpu_mtp.rs"]
mod mtp;

/// A layer's routed experts in the mapped file: gate_up, down, and the per-expert down scale. `'static` because the
/// worker thread holds them: they borrow the `Gguf` the model borrows, and the worker is joined when `GpuG4` drops.
#[derive(Clone)]
struct LayerExps { gate_up: Mat<'static>, down: Mat<'static>, down_scale: Vec<f32> }

/// The expert source of the slot pool: an expert's gate_up rows are `[gate; up]`, handed out as two halves.
struct G4Experts { layers: Vec<Option<LayerExps>>, n_expert: usize, n_used: usize, nf: usize, profile: std::path::PathBuf }

impl ExpertSource for G4Experts {
    fn n_layer(&self) -> usize { self.layers.len() }
    fn n_expert(&self) -> usize { self.n_expert }
    fn n_used(&self) -> usize { self.n_used }
    fn is_moe(&self, il: usize) -> bool { self.layers.get(il).is_some_and(|l| l.is_some()) }
    fn expert(&self, il: usize, e: usize) -> Result<[Tensor<'_>; 3]> {
        let l = self.layers.get(il).and_then(|l| l.as_ref()).with_context(|| format!("layer {il} has no routed experts"))?;
        let (g, d) = (l.gate_up.expert_host(e, self.n_expert), l.down.expert_host(e, self.n_expert));
        let half = g.data.len() / 2;
        let t = |m: &Mat<'static>, data: &'static [u8], rows: usize| Tensor { ty: m.ty, cols: m.cols, rows, data, scale: 1.0 };
        Ok([t(&g, &g.data[..half], self.nf), t(&g, &g.data[half..], self.nf), t(&d, d.data, d.rows)])
    }
    fn profile_path(&self) -> std::path::PathBuf { self.profile.clone() }
}

/// The CPU side: the missed experts' sum, each scaled by its routed weight and its `down_scale`.
struct G4Host { layers: Vec<Option<LayerExps>>, n_expert: usize, nf: usize, n: usize, y: Vec<f32> }

impl HostExperts for G4Host {
    fn ranges(&self, il: usize, experts: &[usize]) -> Vec<(usize, usize)> {
        let Some(l) = &self.layers[il] else { return vec![] };
        [&l.gate_up, &l.down].iter().flat_map(|t| experts.iter().map(|&e| { let d = t.expert_host(e, self.n_expert).data; (d.as_ptr() as usize, d.len()) })).collect()
    }
    fn one(&mut self, il: usize, h: &[f32], sel: &[(usize, f32)]) -> &[f32] {
        let (n, ne) = (self.n, self.n_expert);
        self.y.clear();
        self.y.resize(n, 0.0);
        let Some(l) = &self.layers[il] else { return &self.y };
        if sel.is_empty() { return &self.y; }
        let mats: Vec<(Mat, Mat)> = sel.iter().map(|&(e, _)| (l.gate_up.expert_host(e, ne), l.down.expert_host(e, ne))).collect();
        let dv = super::cpu_experts(&mats, h, self.nf, n);
        for (d, &(e, w)) in dv.chunks_exact(n).zip(sel) {
            let sc = w * l.down_scale[e];
            self.y.iter_mut().zip(d).for_each(|(y, d)| *y += sc * d);
        }
        &self.y
    }
}

struct GLayer {
    attn_norm: Buf,
    q_norm: Buf,
    k_norm: Buf,
    wq: GpuTensor,
    wk: GpuTensor,
    wv: Option<GpuTensor>,
    wo: GpuTensor,
    post_attn_norm: Buf,
    ffn_norm: Buf,
    gate: GpuTensor,
    up: GpuTensor,
    down: GpuTensor,
    post_ffw_norm: Buf,
    moe: Option<GMoe>,
    /// Per-slot K/V caches; the scheduler adds slots after the load and `GpuG4::ensure_slots` extends them.
    kc: Vec<Buf>,
    vc: Vec<Buf>,
    /// A sliding-window layer: its cache is compacted and its stores and attention use row positions.
    swa: bool,
    /// Rows in `kc` and `vc`: `ctx`, or the compacted sliding-window size.
    rows: usize,
    /// Bytes per position row in `kc` and `vc`.
    k_row: usize,
    v_row: usize,
}

struct GMoe {
    post_ffw_norm_1: Buf,
    pre_ffw_norm_2: Buf,
    post_ffw_norm_2: Buf,
    /// router_scale / sqrt(n_embd), so one weighted rms_norm gives the router input
    router_w: Buf,
    router: GpuTensor,
    down_scale: Buf,
}

/// The host mirror of the KV source layers (R3, the resident MTP verify): the MTP drafter reads the target's
/// K/V on the host (`Gemma4Model::kv`), but a resident decode keeps the cache on the card, so every mirrored
/// layer's rows are read back as each pass stores them and kept here in the host's layout (flat `[pos * nkv *
/// hd]` f32 rows from `start`). A sliding-window layer keeps the window's rows (the older ones drop out as the
/// steps advance, as the host cache does); a full-attention layer keeps all of them. The cache is F16 (the
/// mirror reads it back as F16; `enable_kv_mirror` refuses a quantized format).
struct KvMirror {
    /// the mirrored target layers (the K/V owners), ascending
    layers: Vec<usize>,
    /// values per row per layer (`n_kv * hd`)
    roww: Vec<usize>,
    /// per layer, per slot: the flat K rows, the flat V rows, and the first position kept
    per: Vec<Vec<(Vec<f32>, Vec<f32>, usize)>>,
}

/// One F16 K/V row (u16 words) as f32.
fn row_f32(w: &[u16]) -> Vec<f32> {
    let b = unsafe { std::slice::from_raw_parts(w.as_ptr().cast::<u8>(), 2 * w.len()) };
    crate::backend::f16_to_f32(b, w.len())
}

pub struct GpuG4 {
    be: Box<dyn Backend>,
    layers: Vec<GLayer>,
    out_norm: Buf,
    out: GpuTensor,
    ones: Buf,
    /// i32 [position, 0]
    step: Buf,
    /// i32 [cache row of the position, sequence] for the sliding-window layers
    step_row: Buf,
    /// Per-slot leading absolute positions dropped from every sliding-window cache (a multiple of `SWA_DROP_STEP`).
    drop: Vec<usize>,
    /// Slots the K/V caches are allocated for (`ensure_slots` grows them when the scheduler adds slots).
    kv_slots: usize,
    /// Rows each sliding-window layer's cache holds; 0 without compaction.
    swa_cap: usize,
    /// Sliding-window caches are compacted (`STRATA_G4_SWA_FULL` turns it off for A/B and reference runs).
    swa_compact: bool,
    x: Buf, xn: Buf, tmp: Buf, tmp2: Buf,
    q: Buf, q2: Buf, k: Buf, k2: Buf, v: Buf, v2: Buf, ao: Buf, part: Buf,
    g: Buf, u: Buf, mlp: Buf, m1: Buf, m2: Buf,
    rt: Buf, logits_r: Buf, ids: Buf, wts: Buf, slots: Buf, wh: Buf, mi: Buf, gu: Buf, ye: Buf, moe: Buf,
    logits: Buf,
    /// Batched decode's logits (`step_rows`): `t` rows of `n_vocab`, grown to the largest batch seen; None until
    /// the first batched step.
    dl: Option<Buf>,
    ctx: usize,
    n_run: usize,
    /// The routed experts' slots; None for a model without them.
    cache: Option<ExpertCache>,
    src: G4Experts,
    /// The CPU worker for the experts outside the slots; None when every expert is in one (no mailbox at all).
    worker: Option<CpuWorker>,
    /// Routed picks found in a slot and computed on the CPU, and tokens, since the load.
    hits: usize,
    misses: usize,
    tokens: usize,
    adapt_every: usize,
    adapt_swaps: usize,
    /// Time spent in `adapt` (the swaps' copies), for the end-of-run line.
    adapt_time: std::time::Duration,
    adapt_max: std::time::Duration,
    /// The prefill's scratch and expert staging; None with `STRATA_G4_CHUNK=1`.
    pf: Option<prefill::Pf>,
    /// The host mirror of the KV source layers for the resident MTP verify (R3); None without an MTP head.
    kv_mirror: Option<KvMirror>,
    /// The GPU MTP drafter (option B, `--mtp-model`): the assistant's layers on the card, drafting off the
    /// target's own K/V there. None without a head that fits; no K/V mirror is involved when it is on.
    mtp: Option<mtp::Drafter>,
    /// Drafts proposed and accepted since the load (the `STRATA_G4_MTP_STATS` counters).
    drafted: usize,
    accepted: usize,
}

/// Rows a sliding-window cache is compacted in, so every row's position keeps its alignment.
const SWA_DROP_STEP: usize = prefill::SWA_KEY_STEP;

/// Rows a sliding-window layer's cache holds: the window, the largest prefill chunk and one drop step of slack,
/// rounded to the drop step, and never more than the context.
fn swa_cap_for(window: usize, chunk_max: usize, ctx: usize) -> usize {
    (window + chunk_max + SWA_DROP_STEP).next_multiple_of(SWA_DROP_STEP).min(ctx)
}

/// The number of leading positions to discard for a forward of `t` tokens at `p0`: `drop` when they all fit in
/// `cap` rows, else the front rounded up to `SWA_DROP_STEP`. Errors when the rows needed would pass the window of
/// the forward's first query.
fn swa_plan(drop: usize, p0: usize, t: usize, cap: usize, window: usize) -> Result<usize> {
    ensure!(p0 >= drop, "SWA cache: position {p0} is before the {drop} dropped rows");
    if p0 + t - drop <= cap { return Ok(drop); }
    let to = (p0 + t - cap).div_ceil(SWA_DROP_STEP) * SWA_DROP_STEP;
    let k_lo = (p0 + 1).saturating_sub(window);
    ensure!(to <= k_lo, "SWA cache: no room for positions up to {} (cap {cap}, window {window}, drop {drop}, would drop {to})", p0 + t);
    Ok(to)
}

/// Move the first `used` rows of `b` (of `row` bytes each) down by `d` rows in pieces of `d` rows from the front,
/// so no copy reads a row an earlier piece overwrote.
fn swa_shift(be: &dyn Backend, b: &Buf, row: usize, d: usize, used: usize) -> Result<()> {
    let mut i = d;
    while i < used {
        let n = d.min(used - i);
        be.dtod(b, i * row, b, (i - d) * row, n * row)?;
        i += n;
    }
    Ok(())
}

fn up_t(be: &dyn Backend, m: &Mat) -> Result<GpuTensor> {
    be.upload(&Tensor { ty: m.ty, cols: m.cols, rows: m.rows, data: m.data, scale: m.scale })
}

fn up_v(be: &dyn Backend, v: &[f32]) -> Result<Buf> {
    let b = be.zeros::<f32>(v.len())?;
    be.put(v, &b, 0)?;
    Ok(b)
}

/// The VRAM plan of a resident load, before anything is allocated (P1): what the K/V of `slots` slots, the prefill
/// scratch and the pool's margin + mailbox add up to, and how many slots the card's free memory still fits. Pure —
/// tested on synthetic budgets without a GPU.
#[derive(Debug, Default, Clone, Copy)]
pub struct Plan {
    /// The K/V of one slot summed over the layers (`rows` × row bytes, the quantized cache included).
    pub kv_per_slot: usize,
    /// The prefill scratch in bytes (0 without `STRATA_G4_CHUNK > 1`).
    pub scratch: usize,
    /// The VRAM the expert pool must stay above (`--vram-margin` or `STRATA_G4_MARGIN`).
    pub margin: usize,
    /// The expert mailbox room taken off the pool's budget.
    pub mailbox: usize,
}

impl Plan {
    /// The K/V of `slots` slots (slot 0 is allocated with the layers; `ensure_slots` grows the rest).
    pub fn kv(&self, slots: usize) -> usize { self.kv_per_slot * slots }

    /// What the load needs beside the expert pool: KV of every slot, the scratch, the margin and the mailbox.
    pub fn fixed(&self, slots: usize) -> usize { self.kv(slots) + self.scratch + self.margin + self.mailbox }

    /// The error when the fixed part does not fit the `free` bytes left after the weights, or None when it does.
    pub fn check(&self, free: usize, slots: usize) -> Option<String> {
        let fixed = self.fixed(slots);
        if free >= fixed { return None; }
        Some(format!(
            "STRATA_G4_RESIDENT: the plan needs {} MiB above the {} MiB free after the weights \
             (KV of {slots} slots {} MiB + scratch {} MiB + margin {} MiB + mailbox {} MiB); \
             a server already on the card? (lower --parallel or free VRAM)",
            fixed >> 20, free >> 20, self.kv(slots) >> 20, self.scratch >> 20, self.margin >> 20, self.mailbox >> 20))
    }

    /// The most slots the K/V fits in beside the scratch, the margin, the mailbox and an `expert_floor`-byte pool;
    /// 0 when not even one slot fits. The auto-fit (P2) clamps `--parallel` to it instead of failing the load.
    pub fn fit(&self, free: usize, expert_floor: usize) -> usize {
        let rest = self.scratch + self.margin + self.mailbox + expert_floor;
        if self.kv_per_slot == 0 || free <= rest { 0 } else { (free - rest) / self.kv_per_slot }
    }
}

impl GpuG4 {
    /// None unless `STRATA_G4_RESIDENT` is set. `slots` is the scheduler's slot count (`--parallel`): the K/V is
    /// reserved for all of them before the expert pool, so the pool cannot eat the slots' room (P1).
    pub fn open(m: &Gemma4Model, ctx: usize, slots: usize) -> Result<Option<GpuG4>> {
        if std::env::var_os("STRATA_G4_RESIDENT").is_none() { return Ok(None); }
        ensure!(std::env::var_os("STRATA_G4_CPU").is_none(), "STRATA_G4_RESIDENT and STRATA_G4_CPU are both set");
        // The control vector is added to the hidden state between the layers, which only the host forward does.
        #[cfg(feature = "cvec")]
        if m.has_cvec() {
            crate::say!("STRATA_G4_RESIDENT: off, the control vector needs the host forward");
            return Ok(None);
        }
        let cfg = &m.cfg;
        // The decode kernels have only been run with up to 32 experts a token.
        ensure!(cfg.n_used <= 32, "STRATA_G4_RESIDENT: {} experts per token, at most 32 supported", cfg.n_used);
        // The K/V cache is sized by `--ctx` (4096 without it, not the trained 262144): full-attention layers allocate
        // that many rows whole, sliding-window layers the smaller ring below.
        let ctx = if crate::CTX.load(std::sync::atomic::Ordering::Relaxed) != 0 { ctx } else { ctx.min(4096) };
        ensure!(cfg.n_embd_pl == 0 && cfg.kv_from == cfg.n_layer, "STRATA_G4_RESIDENT: the E models (PLE, shared K/V) are not supported");
        ensure!(m.rope_freqs.len() == cfg.hd_full / 2, "rope_freqs has {} entries for head size {}", m.rope_freqs.len(), cfg.hd_full);
        // Proportional rope: the first `rot` pairs turn, every other pair has a factor so large it is the identity.
        let rot = m.rope_freqs.iter().take_while(|&&f| f == 1.0).count();
        ensure!(m.rope_freqs[rot..].iter().all(|&f| f >= 1e20), "rope_freqs is not 1 up to a pair and huge after it");
        let kind = std::env::var("STRATA_DS_BACKEND").ok();
        let be = crate::backend::open(kind.as_deref(), 0)?;
        // `--vram-margin` when given, else 3 GiB: the K/V cache and scratch are allocated after the weights.
        // `STRATA_G4_MARGIN` (MiB) overrides for the tests on cards too small for the default.
        let margin = match std::env::var("STRATA_G4_MARGIN").ok().and_then(|v| v.parse::<usize>().ok()) {
            Some(mb) => mb << 20,
            None => match crate::deepseek::mat::dev_margin() { 0 => 3072 << 20, b => b },
        };
        be.set_vram_margin(margin);
        let n_run = m.n_run();
        let has_swa = cfg.swa[..n_run].iter().any(|&s| s);
        ensure!(!has_swa || cfg.window > 0, "STRATA_G4_RESIDENT: sliding-window layers need a positive attention.sliding_window");
        // The largest prefill chunk `prefill_seq` can pass; the sliding-window ring must hold it beside the window.
        let chunk: usize = std::env::var("STRATA_G4_CHUNK").ok().and_then(|v| v.parse().ok()).unwrap_or(256);
        let swa_compact = has_swa && std::env::var_os("STRATA_G4_SWA_FULL").is_none();
        let swa_cap = if swa_compact { swa_cap_for(cfg.window, chunk.max(1).min(ctx), ctx) } else { 0 };
        let (n, nf) = (cfg.n_embd, cfg.n_ff_exp);
        let be_ref: &dyn Backend = be.as_ref();
        let mut layers = vec![];
        let mut exps: Vec<Option<LayerExps>> = vec![];
        for il in 0..n_run {
            let l: &Layer = &m.layers[il];
            let (nkv, hd) = (cfg.n_kv[il], cfg.hd(il));
            let swa = cfg.swa[il];
            let rows = if swa && swa_compact { swa_cap } else { ctx };
            let moe = match (&l.router, &l.gate_up, &l.down_exps) {
                (Some(router), Some(gu), Some(dn)) if cfg.n_expert > 0 => {
                    let s = 1.0 / (n as f32).sqrt();
                    let rs: Vec<f32> = l.router_scale.as_ref().unwrap().iter().map(|w| w * s).collect();
                    // Sound while `GpuG4` lives: the model owns it and borrows the `Gguf` these slices are in.
                    let st = |m: &Mat| unsafe { std::mem::transmute::<Mat<'_>, Mat<'static>>(*m) };
                    exps.push(Some(LayerExps { gate_up: st(gu), down: st(dn), down_scale: l.down_scale.clone().unwrap() }));
                    Some(GMoe {
                        post_ffw_norm_1: up_v(be_ref, l.post_ffw_norm_1.as_ref().unwrap())?,
                        pre_ffw_norm_2: up_v(be_ref, l.pre_ffw_norm_2.as_ref().unwrap())?,
                        post_ffw_norm_2: up_v(be_ref, l.post_ffw_norm_2.as_ref().unwrap())?,
                        router_w: up_v(be_ref, &rs)?,
                        router: up_t(be_ref, router)?,
                        down_scale: up_v(be_ref, l.down_scale.as_ref().unwrap())?,
                    })
                }
                _ => { exps.push(None); None }
            };
            ensure!(moe.is_some() == (cfg.n_expert > 0), "layer {il}: expert tensors missing");
            let kvw = be_ref.kv_words(rows * nkv * hd, hd) * 2;
            let kvv = be_ref.kv_words_v(rows * nkv * hd, hd) * 2;
            let k_row = be_ref.kv_words(nkv * hd, hd) * 2;
            let v_row = be_ref.kv_words_v(nkv * hd, hd) * 2;
            ensure!(kvw == rows * k_row && kvv == rows * v_row, "layer {il}: K/V row size is not uniform over {rows} rows");
            layers.push(GLayer {
                attn_norm: up_v(be_ref, &l.attn_norm)?,
                q_norm: up_v(be_ref, &l.q_norm)?,
                k_norm: up_v(be_ref, &l.k_norm)?,
                wq: up_t(be_ref, &l.wq)?,
                wk: up_t(be_ref, l.wk.as_ref().unwrap())?,
                wv: l.wv.as_ref().map(|w| up_t(be_ref, w)).transpose()?,
                wo: up_t(be_ref, &l.wo)?,
                post_attn_norm: up_v(be_ref, &l.post_attn_norm)?,
                ffn_norm: up_v(be_ref, &l.ffn_norm)?,
                gate: up_t(be_ref, &l.gate)?,
                up: up_t(be_ref, &l.up)?,
                down: up_t(be_ref, &l.down)?,
                post_ffw_norm: up_v(be_ref, &l.post_ffw_norm)?,
                moe,
                kc: vec![be_ref.alloc(kvw)?],
                vc: vec![be_ref.alloc(kvv)?],
                swa,
                rows,
                k_row,
                v_row,
            });
        }
        let nh = cfg.n_head;
        let hd_max = cfg.hd_swa.max(cfg.hd_full);
        let nkv_max = *cfg.n_kv.iter().max().unwrap();
        let z = |n: usize| be_ref.zeros::<f32>(n);
        let nff = cfg.n_ff.iter().copied().max().unwrap();
        let k = cfg.n_used.max(1);
        let ty = exps.iter().flatten().next().map_or(String::new(), |l| format!("{:?}", l.gate_up.ty));
        let src = G4Experts { layers: exps, n_expert: cfg.n_expert, n_used: cfg.n_used, nf,
            profile: crate::expert_cache::cache_dir().join(format!("gemma4-profile-{}x{}-{}-{ty}.f32", cfg.n_layer, cfg.n_expert, n)) };
        let g = GpuG4 {
            out_norm: up_v(be_ref, &m.out_norm)?,
            out: up_t(be_ref, &m.tok_embd)?,
            ones: up_v(be_ref, &vec![1.0; hd_max])?,
            step: be_ref.zeros::<i32>(2)?,
            step_row: be_ref.zeros::<i32>(2)?,
            drop: vec![0],
            kv_slots: 1,
            swa_cap,
            swa_compact,
            x: z(n)?, xn: z(n)?, tmp: z(n)?, tmp2: z(n)?,
            q: z(nh * hd_max)?, q2: z(nh * hd_max)?, k: z(nkv_max * hd_max)?, k2: z(nkv_max * hd_max)?, v: z(nkv_max * hd_max)?, v2: z(nkv_max * hd_max)?,
            ao: z(nh * hd_max)?, part: z(nh * crate::backend::ATT_SPLITS * crate::backend::att_splits1_mult() * (hd_max + 2))?,
            g: z(nff)?, u: z(nff)?, mlp: z(n)?, m1: z(n)?, m2: z(n)?,
            rt: z(n)?, logits_r: z(cfg.n_expert.max(1))?, ids: be_ref.zeros::<i32>(k)?, wts: z(k)?, slots: be_ref.zeros::<i32>(k)?, wh: z(k)?, mi: z(n)?,
            gu: z(k * 2 * nf.max(1))?, ye: z(k * n)?, moe: z(n)?,
            logits: z(cfg.n_vocab)?,
            dl: None,
            layers, ctx, n_run, cache: None, src, worker: None, hits: 0, misses: 0, tokens: 0,
            adapt_every: std::env::var("STRATA_ADAPT_EVERY").ok().and_then(|v| v.parse().ok()).unwrap_or(8).max(1),
            adapt_swaps: std::env::var("STRATA_ADAPT_SWAPS").ok().and_then(|v| v.parse().ok()).unwrap_or(64),
            adapt_time: Default::default(), adapt_max: Default::default(), pf: None,
            kv_mirror: None, mtp: None, drafted: 0, accepted: 0,
            be,
        };
        let mut g = g;
        // The prefill's scratch before the slots, which take what is left.
        if chunk > 1 {
            let max = |f: fn(&LayerExps) -> &Mat<'static>| g.src.layers.iter().flatten().map(|l| f(l).expert_host(0, cfg.n_expert).data.len()).max().unwrap_or(0);
            let (gub, db) = (max(|l| &l.gate_up), max(|l| &l.down));
            let pf = prefill::Pf::new(g.be.as_ref(), m, chunk.min(ctx), gub, db)
                .with_context(|| format!("prefill scratch of {} tokens (STRATA_G4_CHUNK sets it, 1 = none)", chunk.min(ctx)))?;
            crate::say!("gemma4: prefill scratch {} MB for {} tokens a chunk", pf.bytes() >> 20, chunk.min(ctx));
            g.pf = Some(pf);
        }
        // The plan (P1): reserve the K/V of every slot before the expert pool takes what is left. The weights are
        // already on the card by now, so `free_now` is what the rest has to come from (None on the CPU backend).
        let mut slots = slots.max(1);
        let kv_per_slot: usize = g.layers.iter().map(|l| l.k_row * l.rows + l.v_row * l.rows).sum();
        let mailbox = if cfg.n_expert > 0 { 4 * crate::cpu_worker::Mailbox::new(cfg.n_used, n).stride() * g.n_run + (64 << 20) } else { 0 };
        let plan = Plan { kv_per_slot, scratch: g.pf.as_ref().map_or(0, |pf| pf.bytes()), margin, mailbox };
        // Auto-fit (P2): a card that cannot hold the K/V of all the asked slots serves as many as it can instead
        // of failing the load — the pool then gets the fewer slots' worth of leftover. A load fails only when not
        // even one slot fits, and that error names the parts.
        if let Some(free) = g.be.as_ref().free_now() {
            if let Some(msg) = plan.check(free, slots) {
                let fit = plan.fit(free, 0);
                anyhow::ensure!(fit >= 1, "{msg}");
                crate::say!("gemma4: auto-fit: the K/V of {slots} slots does not fit the {} MiB free ({msg}); serving {fit} slots", free >> 20);
                slots = fit;
            }
            crate::say!("gemma4: plan: {} MiB free → KV({slots}) {} MiB, scratch {} MiB, margin {} MiB, mailbox {} MiB; the experts get the rest",
                free >> 20, plan.kv(slots) >> 20, plan.scratch >> 20, margin >> 20, mailbox >> 20);
        }
        g.ensure_slots(slots)?;
        if cfg.n_expert > 0 { g.pool(cfg.n_used, n, margin)?; }
        crate::say!("gemma4: resident decode on {} ({} layers, ctx {ctx}, rope pairs {rot})", g.be.name(), n_run);
        Ok(Some(g))
    }

    /// The expert slots, last, in the VRAM the rest left above the margin (`STRATA_EXPERT_MB` sets the budget, 0: every
    /// expert on the CPU), and the CPU worker unless every expert got a slot.
    fn pool(&mut self, k: usize, n: usize, margin: usize) -> Result<()> {
        let be = self.be.as_ref();
        // The mailbox is device memory on Vulkan (BAR): its room comes off the budget.
        let mb_bytes = 4 * crate::cpu_worker::Mailbox::new(k, n).stride() * self.n_run + (64 << 20);
        let budget = match std::env::var("STRATA_EXPERT_MB").ok().and_then(|v| v.parse::<usize>().ok()) {
            Some(mb) => mb << 20,
            None => be.mem_info()?.0.saturating_sub(margin + mb_bytes),
        };
        let t = std::time::Instant::now();
        let cache = ExpertCache::new(&self.src, be, budget, margin, 0..self.n_run)?;
        for il in 0..self.n_run {
            let lx = cache.layer(il).context("a layer without expert slots")?;
            // gpu.rs reads gate and up of a slot as one matrix of 2 * nf rows
            ensure!(lx.mats[1].off == lx.mats[0].bytes, "layer {il}: the up half of gate_up does not follow its gate half in a slot");
        }
        crate::say!("gemma4: {} of {} experts in {} MB of VRAM slots ({:.1} s)", cache.resident_count(), cache.total_experts(),
            cache.slot_bytes_total() >> 20, t.elapsed().as_secs_f64());
        if !(cache.fully_resident() && be.moe_mailbox_optional()) {
            let host = G4Host { layers: self.src.layers.clone(), n_expert: self.src.n_expert, nf: self.src.nf, n, y: vec![] };
            self.worker = Some(CpuWorker::with(be, k, n, (0..self.n_run).collect(), move || host)?);
        }
        self.cache = Some(cache);
        Ok(())
    }

    /// The slots the K/V caches are allocated for — the auto-fit (P2) cap the scheduler clamps `--parallel` to.
    pub fn kv_slots(&self) -> usize { self.kv_slots }

    /// Grow the K/V caches to `n` slots (the scheduler adds slots after the load). The extra rows are what is left
    /// above the margin; a failure here fails the load rather than silently dropping slots.
    pub fn ensure_slots(&mut self, n: usize) -> Result<()> {
        if n <= self.kv_slots { return Ok(()); }
        let be = self.be.as_ref();
        for l in self.layers.iter_mut() {
            while l.kc.len() < n {
                l.kc.push(be.alloc(l.k_row * l.rows)?);
                l.vc.push(be.alloc(l.v_row * l.rows)?);
            }
        }
        self.drop.resize(n, 0);
        self.kv_slots = n;
        crate::say!("gemma4: resident K/V cache grown to {n} slots");
        Ok(())
    }

    /// Turn on the host K/V mirror for the resident MTP verify (R3): `layers` are the target K/V owner layers
    /// the drafter reads (`MtpDrafter::kv_mirror_layers`). Every pass that stores K/V rows syncs them into the
    /// mirror (see `sync_kv_mirror`), and `Gemma4Model::kv` serves the drafter from it. The mirror reads the
    /// cache back as F16, so a quantized K/V format has none; the verify runs through `step_rows`, which needs
    /// the prefill scratch (`STRATA_G4_CHUNK > 1`).
    pub fn enable_kv_mirror(&mut self, cfg: &Gemma4Config, layers: &[usize]) -> Result<()> {
        ensure!(self.kv_mirror.is_none(), "enable_kv_mirror: already on");
        ensure!(self.pf.is_some(), "enable_kv_mirror: the resident MTP verify needs the prefill scratch (STRATA_G4_CHUNK > 1)");
        ensure!(std::env::var_os("STRATA_G4_DUMP").is_none(), "enable_kv_mirror: STRATA_G4_DUMP traces the one-token path, which the MTP verify does not take");
        let be = self.be.as_ref();
        // F16 is the one format whose words are the values (2 bytes each); anything else would need a dequant here.
        ensure!(be.kv_words(64, 256) == 64 && be.kv_words_v(64, 256) == 64,
            "enable_kv_mirror: the K/V mirror reads the cache back as F16, but the K/V format is quantized (unset STRATA_KV*)");
        let mut layers = layers.to_vec();
        layers.sort_unstable();
        layers.dedup();
        ensure!(!layers.is_empty() && layers.iter().all(|&il| il < self.n_run),
            "enable_kv_mirror: the layers {:?} do not fit the {} resident layers", layers, self.n_run);
        let roww = layers.iter().map(|&il| cfg.n_kv[il] * cfg.hd(il)).collect();
        let per = layers.iter().map(|_| vec![]).collect();
        let msg = layers.iter().map(|l| l.to_string()).collect::<Vec<_>>().join(", ");
        self.kv_mirror = Some(KvMirror { layers, roww, per });
        crate::say!("gemma4: resident MTP verify — the K/V mirror of layer(s) {msg}");
        Ok(())
    }

    /// Clear the mirror's rows of one slot (its state is starting over).
    pub(super) fn clear_kv_mirror(&mut self, slot: usize) {
        let Some(mir) = &mut self.kv_mirror else { return };
        for per in mir.per.iter_mut() {
            if let Some((k, v, start)) = per.get_mut(slot) { k.clear(); v.clear(); *start = 0; }
        }
    }

    /// Take the newest `drop` rows of every mirrored layer back out (an MTP verify whose draft was rejected):
    /// the mirror only — the card's stale rows are overwritten by the next step at the same position.
    pub(super) fn rollback_kv_mirror(&mut self, slot: usize, drop: usize) {
        let Some(mir) = &mut self.kv_mirror else { return };
        for (li, per) in mir.per.iter_mut().enumerate() {
            let Some((k, v, _)) = per.get_mut(slot) else { continue };
            let cut = drop * mir.roww[li];
            assert!(cut <= k.len() && cut <= v.len(), "rollback_kv_mirror: layer {} holds {} rows, less than the {drop} to drop", mir.layers[li], k.len() / mir.roww[li]);
            k.truncate(k.len() - cut);
            v.truncate(v.len() - cut);
        }
    }

    /// The mirrored K/V rows of one slot and K/V owner layer, in the host layout (flat `[pos * nkv * hd]` rows
    /// from `start`): what `Gemma4Model::kv` serves the MTP drafter. Empty without the mirror or for a layer
    /// it does not hold.
    pub fn kv(&self, slot: usize, il: usize) -> (&[f32], &[f32], usize) {
        let Some(mir) = &self.kv_mirror else { return (&[], &[], 0) };
        let Ok(li) = mir.layers.binary_search(&il) else { return (&[], &[], 0) };
        let Some((k, v, start)) = mir.per[li].get(slot) else { return (&[], &[], 0) };
        (k, v, *start)
    }

    /// Read back the K/V rows of the mirrored layers for the positions `lo..end` of `slot` — a pass just wrote
    /// them — and keep the mirror in step: a sliding-window layer drops the rows older than its window, as the
    /// host cache does (`swa_keep_from`). The caller's pass has synced the backend.
    fn sync_kv_mirror(&mut self, m: &Gemma4Model, slot: usize, lo: usize, end: usize) -> Result<()> {
        let Some(mir) = self.kv_mirror.as_mut() else { return Ok(()) };
        let cfg = &m.cfg;
        let (be, layers, drop) = (&self.be, &self.layers, &self.drop);
        for (li, &il) in mir.layers.iter().enumerate() {
            let l = &layers[il];
            let (nkv, hd) = (cfg.n_kv[il], cfg.hd(il));
            let keep_lo = if l.swa { super::swa_keep_from(end, cfg.window) } else { 0 };
            while mir.per[li].len() <= slot { mir.per[li].push((vec![], vec![], 0)); }
            let (k, v, start) = &mut mir.per[li][slot];
            if keep_lo > *start {
                let cut = (keep_lo - *start) * nkv * hd;
                // The cut can outrun the mirror: a fresh slot's prefill of a window-plus-tokens prompt syncs here
                // with the mirror still empty, and a reused slot fed a segment longer than the window is short by
                // the same arithmetic. Everything before `keep_lo` is outside the window and read by nothing, so
                // drop what exists and start over; the append below (from `lo.max(keep_lo)`) refills `[keep_lo, end)`.
                if cut > k.len() { k.clear(); v.clear(); } else { k.drain(..cut); v.drain(..cut); }
                *start = keep_lo;
            }
            // The compacted sliding-window layers keep their rows at `pos - drop`; every other layer at `pos`.
            let roww = be.kv_words(nkv * hd, hd);
            for pos in lo.max(keep_lo)..end {
                let phys = if l.swa && self.swa_compact { pos - drop[slot] } else { pos };
                let kb = be.get::<u16>(&l.kc[slot], phys * roww, nkv * hd)?;
                let vb = be.get::<u16>(&l.vc[slot], phys * roww, nkv * hd)?;
                k.extend_from_slice(&row_f32(&kb));
                v.extend_from_slice(&row_f32(&vb));
            }
            debug_assert_eq!(k.len(), (end - *start) * nkv * hd, "the mirror of layer {il} is not the rows [{start}, {end})");
        }
        Ok(())
    }

    /// Make room for the `t` positions `p0..` in the sliding-window caches: when they pass `swa_cap`, move the rows
    /// still needed down by `d` (a multiple of `SWA_DROP_STEP`, so a quantized row keeps its alignment) and record
    /// the drop. `p0 == 0` starts a new sequence and resets the drop.
    fn compact_swa(&mut self, slot: usize, p0: usize, t: usize, window: usize) -> Result<()> {
        Self::compact_swa_parts(&mut self.drop, slot, &self.layers, self.be.as_ref(), self.swa_compact, self.swa_cap, p0, t, window)
    }

    #[allow(clippy::too_many_arguments)]
    fn compact_swa_parts(drop: &mut Vec<usize>, slot: usize, layers: &[GLayer], be: &dyn Backend, swa_compact: bool, swa_cap: usize,
                         p0: usize, t: usize, window: usize) -> Result<()> {
        let drop = &mut drop[slot];
        if p0 == 0 { *drop = 0; }
        if !swa_compact { return Ok(()); }
        let new_drop = swa_plan(*drop, p0, t, swa_cap, window)?;
        let d = new_drop - *drop;
        if d > 0 {
            let used = p0 - *drop;
            for l in layers.iter().filter(|l| l.swa && l.rows == swa_cap) {
                for (b, row) in [(&l.kc[slot], l.k_row), (&l.vc[slot], l.v_row)] {
                    swa_shift(be, b, row, d, used)?;
                }
            }
            *drop = new_drop;
        }
        Ok(())
    }

    /// One token of `slot` at position `pos` (the host forward's `x` is its scaled embedding). The logits when
    /// `want`, and the post-final-norm hidden when the K/V mirror (the host drafter) or the GPU drafter is on
    /// (its input; empty otherwise).
    pub fn step(&mut self, m: &Gemma4Model, slot: usize, x: &[f32], pos: usize, want: bool) -> Result<(Vec<f32>, Vec<f32>)> {
        ensure!(slot < self.kv_slots, "resident decode: slot {slot} has no K/V cache (call ensure_slots)");
        ensure!(pos < self.ctx, "resident decode: position {pos} is past the {} reserved for the K/V cache", self.ctx);
        // Once, before the retry loop: a retried token must not shift the cache twice.
        self.compact_swa(slot, pos, 1, m.cfg.window)?;
        let dump = std::env::var_os("STRATA_G4_DUMP").is_some();
        let mut last = None;
        let (logits, hidden) = loop {
            let seq = self.worker.as_mut().map_or(0, |w| w.begin());
            let r = self.run(m, slot, x, pos, want, seq)?;
            // A Vulkan combine gave up waiting for the CPU worker (a cold drive) and the rest of the submission was
            // skipped. A token runs again whole from its embedding: its K/V stores write the same rows.
            if !self.be.stalled() { break r; }
            ensure!(!dump, "a MoE combine gave up waiting for the CPU worker in a STRATA_G4_DUMP run");
            let w = self.worker.as_ref().context("a MoE combine gave up waiting, but there is no CPU worker")?;
            let il = w.stalled_layer().context("a MoE combine gave up waiting, but no layer says so")?;
            ensure!(last != Some(il), "moe_combine: the GPU does not see the CPU expert worker's answers. On an AMD RX 9000 \
                (RDNA4) GPU set radv_device_coherent_memory=true in the environment");
            last = Some(il);
            w.wait_done(il)?;
        };
        // R3: the K/V mirror takes the row this step wrote (the MTP drafter reads it on the host).
        if self.kv_mirror.is_some() { self.sync_kv_mirror(m, slot, pos, pos + 1)?; }
        self.tokens += 1;
        if let (Some(cache), Some(w)) = (self.cache.as_mut(), self.worker.as_ref()) {
            for il in 0..self.n_run {
                let r = w.routing(il);
                let hit = r.iter().filter(|p| p.2 >= 0).count();
                self.hits += hit;
                self.misses += r.len() - hit;
                cache.record(il, &r.iter().map(|p| p.0).collect::<Vec<_>>());
            }
            // Between tokens, with the queue idle: the slots a swap overwrites are read by nothing.
            if self.tokens % self.adapt_every == 0 {
                let t = std::time::Instant::now();
                cache.adapt(&self.src, self.be.as_ref(), self.adapt_swaps)?;
                self.adapt_time += t.elapsed();
                self.adapt_max = self.adapt_max.max(t.elapsed());
            }
        }
        Ok((logits, hidden))
    }

    fn run(&self, m: &Gemma4Model, slot: usize, x: &[f32], pos: usize, want: bool, seq: u32) -> Result<(Vec<f32>, Vec<f32>)> {
        let cfg = &m.cfg;
        let (n, nf, eps, nh, nk) = (cfg.n_embd, cfg.n_ff_exp, cfg.eps, cfg.n_head, cfg.n_used);
        let be = self.be.as_ref();
        be.put(&[pos as i32, seq as i32], &self.step, 0)?;
        be.put(&[(pos - self.drop[slot]) as i32, seq as i32], &self.step_row, 0)?;
        be.put(x, &self.x, 0)?;
        let rot = m.rope_freqs.iter().take_while(|&&f| f == 1.0).count();
        let gq = { let t = att_gqa_min(); if pos + 1 < t as usize { i32::MAX } else { 0 } };
        let a = |b: &Buf| b.addr();
        let step = a(&self.step);
        let step_row = a(&self.step_row);
        // test aid: STRATA_G4_DUMP writes the host forward's trace points from the card, one sync each
        let dump = std::env::var_os("STRATA_G4_DUMP").is_some();
        let tr = |name: &str, il: usize, b: &Buf, n: usize| -> Result<()> {
            if dump { be.sync()?; m.tr(name, il as i32, &be.get::<f32>(b, 0, n)?); }
            Ok(())
        };
        for il in 0..self.n_run {
            let l = &self.layers[il];
            let (nkv, hd, swa) = (cfg.n_kv[il], cfg.hd(il), cfg.swa[il]);
            let (base, hi, n_rot) = if swa { (cfg.base_swa, hd / 2, hd) } else { (cfg.base_full, rot, hd) };
            let ml = &m.layers[il];
            // attention
            be.rms_norm(a(&self.x), n, a(&l.attn_norm), a(&self.xn), n, n, 1, eps)?;
            be.gemv(&l.wq, a(&self.xn), a(&self.q))?;
            be.gemv(&l.wk, a(&self.xn), a(&self.k))?;
            match &l.wv {
                Some(wv) => be.gemv(wv, a(&self.xn), a(&self.v))?,
                None => be.dtod(&self.k, 0, &self.v, 0, 4 * nkv * hd)?,
            }
            be.rms_norm(a(&self.q), hd, a(&l.q_norm), a(&self.q2), hd, hd, nh, eps)?;
            be.rms_norm(a(&self.k), hd, a(&l.k_norm), a(&self.k2), hd, hd, nkv, eps)?;
            be.rms_norm(a(&self.v), hd, a(&self.ones), a(&self.v2), hd, hd, nkv, eps)?;
            be.rope_pairs(a(&self.q2), hd, nh, nh, n_rot, step, base, 0, hi)?;
            be.rope_pairs(a(&self.k2), hd, nkv, nkv, n_rot, step, base, 0, hi)?;
            // A compacted sliding layer stores and attends in cache rows (`step_row`); `STRATA_G4_SWA_FULL` and a
            // layout without a ring keep the absolute step, where no row has been dropped.
            let compacted = swa && self.swa_compact;
            let (store_step, att_step) = if compacted { (step_row, step_row) } else { (step, step) };
            be.kv_store(a(&self.k2), a(&self.v2), a(&l.kc[slot]), a(&l.vc[slot]), nkv * hd, 1, store_step, hd)?;
            let win = if swa { cfg.window } else { 0 };
            be.attn_decode_gq(a(&self.q2), a(&l.kc[slot]), a(&l.vc[slot]), 0, a(&self.ao), a(&self.part), att_step, nh, nkv, hd, 1.0, gq, 1, 0, win)?;
            be.gemv(&l.wo, a(&self.ao), a(&self.tmp))?;
            be.rms_norm(a(&self.tmp), n, a(&l.post_attn_norm), a(&self.tmp2), n, n, 1, eps)?;
            be.add(a(&self.x), a(&self.tmp2), n)?;
            tr("attn_out", il, &self.x, n)?;
            // dense FFN
            let nff = cfg.n_ff[il];
            be.rms_norm(a(&self.x), n, a(&l.ffn_norm), a(&self.xn), n, n, 1, eps)?;
            be.gemv(&l.gate, a(&self.xn), a(&self.g))?;
            be.gemv(&l.up, a(&self.xn), a(&self.u))?;
            be.geglu(a(&self.g), nff, a(&self.u), nff, nff, 1)?;
            be.gemv(&l.down, a(&self.g), a(&self.mlp))?;
            match &l.moe {
                None => be.rms_norm(a(&self.mlp), n, a(&l.post_ffw_norm), a(&self.tmp2), n, n, 1, eps)?,
                Some(mo) => {
                    be.rms_norm(a(&self.mlp), n, a(&mo.post_ffw_norm_1), a(&self.m1), n, n, 1, eps)?;
                    be.rms_norm(a(&self.x), n, a(&mo.router_w), a(&self.rt), n, n, 1, eps)?;
                    be.gemv(&mo.router, a(&self.rt), a(&self.logits_r))?;
                    tr("ffn_moe_logits", il, &self.logits_r, cfg.n_expert)?;
                    // The route copies `mi` to the CPU worker when an expert missed.
                    be.rms_norm(a(&self.x), n, a(&mo.pre_ffw_norm_2), a(&self.mi), n, n, 1, eps)?;
                    let cache = self.cache.as_ref().context("expert layer without slots")?;
                    let lx = cache.layer(il).context("expert layer without slots")?;
                    let (mb, h_off, y_off) = match &self.worker {
                        Some(w) => (w.dev() + (4 * il * w.layout().stride()) as u64, w.layout().h(), w.layout().y()),
                        None => (0, 0, 0),
                    };
                    be.moe_route(a(&self.logits_r), cfg.n_expert, nk, 0.0, lx.table_dev.addr(), a(&self.ids), a(&self.wts), a(&self.slots),
                        a(&self.wh), a(&self.mi), mb, n, h_off, step, 1, 0, false, 0, 0)?;
                    // The weights of the slots' experts times their down scale (the worker scales its own).
                    be.gather_mul(a(&self.wh), a(&self.ids), a(&mo.down_scale), nk)?;
                    let [(wg, sg), _, (wd, sd)] = cache.mat_addrs(lx);
                    let [mg, _, md] = lx.mats;
                    be.moe_gemv(mg.ty, 2 * nf, mg.cols, wg, sg, a(&self.slots), nk, a(&self.mi), n, nk, a(&self.gu), None, 0)?;
                    be.geglu(a(&self.gu), 2 * nf, a(&self.gu) + 4 * nf as u64, 2 * nf, nf, nk)?;
                    be.moe_gemv(md.ty, md.rows, md.cols, wd, sd, a(&self.slots), nk, a(&self.gu), 2 * nf, 1, a(&self.ye), None, 0)?;
                    be.memset(&self.moe)?;
                    be.moe_combine(a(&self.moe), a(&self.ye), a(&self.wh), nk, 0, 0, mb, y_off, step, a(&self.slots), n, 1)?;
                    be.rms_norm(a(&self.moe), n, a(&mo.post_ffw_norm_2), a(&self.m2), n, n, 1, eps)?;
                    tr("ffn_mlp", il, &self.m1, n)?;
                    tr("ffn_moe", il, &self.m2, n)?;
                    be.add(a(&self.m1), a(&self.m2), n)?;
                    be.rms_norm(a(&self.m1), n, a(&l.post_ffw_norm), a(&self.tmp2), n, n, 1, eps)?;
                }
            }
            be.add_scale(a(&self.x), a(&self.tmp2), n, ml.out_scale)?;
            tr("l_out", il, &self.x, n)?;
        }
        if !want { be.sync()?; return Ok((vec![], vec![])); }
        be.rms_norm(a(&self.x), n, a(&self.out_norm), a(&self.xn), n, n, 1, eps)?;
        be.gemv(&self.out, a(&self.xn), a(&self.logits))?;
        if cfg.softcap > 0.0 { be.softcap(a(&self.logits), cfg.n_vocab, cfg.softcap)?; }
        be.sync()?;
        let logits = be.get::<f32>(&self.logits, 0, cfg.n_vocab)?;
        // The hidden the MTP drafter consumes (the post-final-norm state of this position): read back when the
        // K/V mirror (the host drafter) or the GPU drafter is on — the GPU drafter takes the hidden from the host
        // too (`Gemma4Model::draft_gpu`), it only reads the K/V on the card.
        let hidden = if self.kv_mirror.is_some() || self.mtp.is_some() { be.get::<f32>(&self.xn, 0, n)? } else { vec![] };
        Ok((logits, hidden))
    }
}

impl Drop for GpuG4 {
    fn drop(&mut self) {
        // The worker first: it reads the mapped experts and writes the mailbox.
        self.worker = None;
        let Some(cache) = &self.cache else { return };
        let picks = self.hits + self.misses;
        if picks > 0 {
            crate::say!("gemma4: experts {:.1}% in VRAM over {} tokens ({} swaps in {:.0} ms, the longest adapt {:.1} ms)", 100.0 * self.hits as f64 / picks as f64,
                self.tokens, cache.swaps, self.adapt_time.as_secs_f64() * 1e3, self.adapt_max.as_secs_f64() * 1e3);
        }
        if let Err(e) = cache.save_profile() { crate::say!("gemma4: expert profile not saved: {e:#}"); }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The plan (P1) on synthetic budgets: `fixed` adds up, `check` refuses what does not fit with a message that
    /// names the parts, and `fit` counts the slots that fit beside the fixed cost (the auto-fit of R4).
    #[test]
    fn plan_budget_arithmetic() {
        // A 26B-like split: 2 GiB KV a slot, 1 GiB scratch, 3 GiB margin, 0.5 GiB mailbox, 30 GiB free.
        let p = Plan { kv_per_slot: 2 << 30, scratch: 1 << 30, margin: 3 << 30, mailbox: 512 << 20 };
        assert_eq!(p.kv(4), 8 << 30);
        assert_eq!(p.fixed(4), (12 << 30) + (512 << 20));
        assert!(p.check(30 << 30, 4).is_none());
        let msg = p.check(10 << 30, 4).unwrap();
        assert!(msg.contains("lower --parallel"), "the refusal names the way out: {msg}");
        // fit: 30 GiB free, no expert floor → (30 − 4.5) / 2 = 12 slots; with a 20 GiB expert floor → 2.
        assert_eq!(p.fit(30 << 30, 0), 12);
        assert_eq!(p.fit(30 << 30, 20 << 30), 2);
        // Nothing fits when the fixed cost alone eats the card, and a plan without KV fits any number of slots.
        assert_eq!(p.fit(4 << 30, 0), 0);
        assert_eq!(Plan::default().fit(usize::MAX, 0), 0);
        assert!(Plan::default().check(0, 4).is_none());
    }

    /// The sliding-window compaction planner keeps the window of every forward's first query and never drops a row
    /// a later query needs, at the ring's size and over a long run of chunks and single tokens.
    #[test]
    fn swa_plan_keeps_the_window_of_the_first_query() {
        for &(window, chunk, ctx) in &[(1024usize, 256usize, 4096usize), (1024, 512, 16384), (1024, 1, 2048), (512, 256, 512)] {
            let cap = swa_cap_for(window, chunk.max(1).min(ctx), ctx);
            assert!(cap >= window + chunk.max(1).min(ctx) || cap == ctx, "cap {cap} for window {window} chunk {chunk} ctx {ctx}");
            assert_eq!(cap % SWA_DROP_STEP, 0, "cap {cap} is not a multiple of the drop step");
            let mut drop = 0usize;
            let mut p0 = 0usize;
            let mut last_shift = None;
            while p0 + chunk <= ctx {
                if p0 == 0 { drop = 0; }
                let t = chunk.min(ctx - p0);
                let next = swa_plan(drop, p0, t, cap, window).unwrap();
                if next != drop {
                    assert_eq!(next % SWA_DROP_STEP, 0);
                    assert!(next > drop);
                    let k_lo = (p0 + 1).saturating_sub(window);
                    assert!(next <= k_lo, "drop {next} passes k_lo {k_lo} at p0 {p0}");
                    if let Some(prev) = last_shift { assert!(p0 - prev >= SWA_DROP_STEP, "shifts closer than the drop step at {p0}"); }
                    last_shift = Some(p0);
                }
                drop = next;
                // every position a query of this forward reads must still be in the buffer
                assert!(p0 + t - drop <= cap, "positions {}..{} do not fit cap {cap} at drop {drop}", p0, p0 + t);
                p0 += t;
            }
            // a single forward larger than the ring minus the window cannot be placed: refuse rather than drop a needed row
            assert!(swa_plan(0, 0, cap + 1, cap, window).is_err());
        }
        assert_eq!(swa_cap_for(1024, 256, 4096), 1408);
        assert_eq!(swa_cap_for(1024, 256, 1024), 1024);
        assert!(swa_plan(0, 100, 1, 1408, 1024).is_ok());
        assert!(swa_plan(0, 0, 1409, 1408, 1024).is_err());
        assert_eq!(swa_plan(0, 1500, 1, 1408, 1024).unwrap(), 128);
    }

    /// K/V rows of a quantized cache are a whole number of storage words per position (compaction copies rows whole;
    /// a mode whose row does not divide the buffer would break the row offsets).
    #[test]
    fn kv_row_bytes_divide_the_cache() {
        for &mode in &[0u32, 1, 2, 3, 4, 5, 6, 7] {
            if crate::cuda::kv_turbo(mode) { continue; } // turbo caches are not the Gemma resident layout
            for &(nkv, hd) in &[(8usize, 256usize), (2, 512), (4, 128)] {
                let rows = 1408usize;
                let words = crate::cuda::kv_mode_words(mode, rows * nkv * hd, hd);
                let per_row = crate::cuda::kv_mode_words(mode, nkv * hd, hd);
                assert_eq!(words, rows * per_row, "mode {mode} nkv {nkv} hd {hd}: {words} != {rows} * {per_row}");
            }
        }
    }
}
