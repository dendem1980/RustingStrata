//! Continuous batching for `serve` (gemma4): one thread owns the model and its slots; every request runs on its
//! own thread and talks to the scheduler through channels. The decode steps of all running requests share one
//! `step_rows` forward; the prompts being fed take a slice of tokens per round — about `STRATA_G4_PREFILL_SHARE`
//! (default 0.5) of the last decode round's time, at the measured prefill rate, never below one `STRATA_G4_CHUNK`
//! — so a long prompt interleaves
//! with the decode of the other slots instead of stalling them for its duration (all of it when nothing decodes).
//! A request that leaves (or stops on a stop string) frees its slot, and the next queued prompt takes it.
//!
//! Phase 5 adds the MTP head (`--mtp-model`): every round drafts the token after each running request's next
//! (with a raw greedy sampler — no grammar, no sampling — and budget room) and the batch carries the slot's
//! `[next, draft]` verify pair next to each other, so an accepted draft is a token of the following round without
//! a forward. The batch mixes verify pairs with the plain steps of the other slots — one forward for all of them.
use super::forward::Gemma4Model;
use super::mtp::MtpDrafter;
use crate::gguf::Gguf;
use std::collections::VecDeque;
use std::sync::mpsc::{Receiver, Sender};
use std::time::Instant;

/// One request's place in the scheduler.
pub struct Job {
    /// The prompt: a token id and, at the image markers, the projected embedding (None for text tokens).
    pub seq: Vec<(u32, Option<Vec<f32>>)>,
    /// The request's sampling fields over the server's sampler (its grammar is the sampler's `limit`; None when it
    /// has neither): a raw greedy sampler picks exactly as before sampling, any sampling draws from it.
    pub smp: crate::ops::Sampler,
    /// The reply's token budget (`max_tokens`, already capped by the context).
    pub n: usize,
    /// The tokens that end the reply (EOS and the end-of-turn token).
    pub stop: Vec<u32>,
    /// Per-request control vector toggle (None: server default).
    pub cvec: Option<bool>,
    /// This request's id, for `Cmd::Cancel`.
    pub owner: u64,
    /// Where the tokens and the end go.
    pub back: Sender<Ev>,
}

/// What the scheduler sends a request while it runs.
pub enum Ev {
    /// A generated token; the request decodes and streams it.
    Tok(u32),
    /// The reply ended.
    Done { prompt: usize, cached: usize, completion: usize, prefill_s: f64, finish: &'static str },
    /// The prompt could not be fed; the request answers the error.
    Err(String),
}

/// A request thread's command to the scheduler.
pub enum Cmd {
    Chat(Job),
    /// The request ended early (a stop string, or its client is gone): drop its slot.
    Cancel(u64),
    /// End the scheduler (the model and its KV go with the thread).
    Stop,
}

/// One running request.
struct Act {
    slot: usize,
    owner: u64,
    prompt: usize,
    cached: usize,
    out: Vec<u32>,
    /// The request's sampler (its grammar in `limit`): a raw greedy one picks as before, any sampling draws.
    smp: crate::ops::Sampler,
    /// The tokens left in the budget.
    n: usize,
    stop: Vec<u32>,
    /// The logits of the last token; None once the request ended.
    logits: Option<Vec<f32>>,
    /// An accepted draft, already in the caches: the next round emits it without a forward (the logits are
    /// those after it). None when the last draft was rejected or none was drafted.
    ahead: Option<u32>,
    /// This request's MTP stats: drafts proposed and accepted, and the time spent in the drafter. The verify
    /// shares the batched forward, so it has no time of its own to report.
    mtp_drafted: u64,
    mtp_accepted: u64,
    t_dra: f64,
    prefill_s: f64,
    back: Sender<Ev>,
    done: bool,
}

impl Act {
    fn finish(&mut self, finish: &'static str) {
        self.done = true;
        let _ = self.back.send(Ev::Done { prompt: self.prompt, cached: self.cached, completion: self.out.len(), prefill_s: self.prefill_s, finish });
    }
}

/// A request whose prompt is being fed a slice of tokens per round (the interleave): `fed` tokens of `seq` are in
/// the slot's caches; the round that feeds up to `seq.len() - 1` steps the last token for its logits and the
/// request joins `act`. `t0` is the admission time, so `prefill_s` covers the whole feed.
struct Pre {
    slot: usize,
    owner: u64,
    prompt: usize,
    cached: usize,
    seq: Vec<(u32, Option<Vec<f32>>)>,
    fed: usize,
    t0: Instant,
    /// The request's sampler (its grammar in `limit`).
    smp: crate::ops::Sampler,
    n: usize,
    stop: Vec<u32>,
    back: Sender<Ev>,
}

/// The scheduler thread: owns the GGUF (and with it the model's weights), runs the prefills and the batched
/// decode steps, and answers the requests through their channels. Ends when every request handle is dropped
/// (the senders disconnect) or on `Cmd::Stop`; `done` is set on the way out (also on a panic), so the loader
/// can wait for the model's teardown before it frees the GPUs. `ready` reports the model load and the warm-up
/// back to the loader, which fails the load on an error instead of serving requests against a dead thread.
/// `aux` is the MTP head's GGUF (`--mtp-model`): the thread owns it and builds the drafter from it.
pub fn run(g: Gguf, aux: Option<Gguf>, wids: Vec<u32>, rx: Receiver<Cmd>, slots: usize, done: std::sync::Arc<std::sync::atomic::AtomicBool>, ready: std::sync::mpsc::Sender<anyhow::Result<()>>) {
    struct Guard(std::sync::Arc<std::sync::atomic::AtomicBool>);
    impl Drop for Guard { fn drop(&mut self) { self.0.store(true, std::sync::atomic::Ordering::Relaxed); } }
    let _guard = Guard(done);
    // The model with the scheduler's slot count: the resident load reserves the K/V of all of them before the
    // expert pool (P1), and an auto-fit (P2) may serve fewer slots than asked — the clamp below follows it.
    let mut m = match Gemma4Model::new_par(&g, slots) {
        Ok(m) => m,
        Err(e) => { let _ = ready.send(Err(e)); return; }
    };
    let slots = m.resident_kv_slots().map_or(slots, |cap| slots.min(cap));
    // The MTP head: the GPU drafter (option B) when the decode is resident and the assistant fits — it drafts off
    // the card's own K/V, no host mirror. A head that does not fit the card is not fatal: the host drafter takes
    // over (its mirror too); only a host drafter that does not fit the target fails the load.
    let mut gpu_mtp = false;
    if m.is_resident() {
        if let Some(a) = &aux {
            match m.enable_gpu_mtp(a) {
                Ok(()) => { gpu_mtp = true; crate::say!("gemma4: the MTP drafter runs on the card"); }
                Err(e) => crate::say!("gemma4: the GPU MTP drafter is unavailable ({e:#}); the host drafter takes over"),
            }
        }
    }
    // The MTP head borrows the aux GGUF, which the thread owns for its whole life; a head that does not fit the
    // target fails the load (like the model itself).
    let mtp = if gpu_mtp {
        None
    } else {
        match &aux {
            Some(a) => match MtpDrafter::new(a, &m.cfg) { Ok(d) => Some(d), Err(e) => { let _ = ready.send(Err(e)); return; } },
            None => None,
        }
    };
    // The resident MTP verify (R3): the drafter reads the target's K/V through the host mirror of the K/V
    // owner layers, which the resident decode keeps in step with the card's cache.
    if m.is_resident() && !gpu_mtp {
        if let Some(d) = &mtp {
            if let Err(e) = m.enable_kv_mirror(d.kv_mirror_layers()) { let _ = ready.send(Err(e)); return; }
        }
    }
    // The load warm-up (`serve::warm_up`): the tokens were encoded by the caller, which has the tokenizer.
    // A panic here is not fatal (the model is clean after `reset`); it only loses the warm-up.
    if !wids.is_empty() {
        let t = Instant::now();
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| m.prefill(&wids)));
        m.reset();
        match res {
            Ok(_) => crate::say!("warm-up: {} tokens in {:.1} s", wids.len(), t.elapsed().as_secs_f32()),
            Err(_) => crate::say!("warm-up failed (continuing without it)"),
        }
    }
    // The scheduler owns the GGUF: start its deferred page-cache preload now, after the load and warm-up.
    g.start_deferred_preload();
    // The slots the requests run on: grown before the load is reported, so a failure (VRAM for the K/V of `slots`)
    // fails the load with its message instead of panicking the thread while serving (P1).
    let mut slot_err = None;
    while m.n_slots() < slots {
        if let Err(e) = m.try_add_slot() { slot_err = Some(e); break; }
    }
    if let Some(e) = slot_err { let _ = ready.send(Err(e)); return; }
    let _ = ready.send(Ok(()));
    let mtp_stats = std::env::var_os("STRATA_G4_MTP_STATS").is_some();
    let mut s = Sched { m, mtp, gpu_mtp, draft_err: false, mtp_stats, act: vec![], pending: VecDeque::new(), pre: vec![], free: (0..slots).collect(), last: vec![0; slots], slot_emb: vec![vec![]; slots], tick: 0, dec_ms: 0.0, rate: None };
    loop {
        // Every pending command; when nothing runs or is queued, wait for one (a disconnect ends the thread).
        loop {
            let c = if s.act.is_empty() && s.pending.is_empty() && s.pre.is_empty() {
                match rx.recv() { Ok(c) => Some(c), Err(_) => return }
            } else {
                match rx.try_recv() { Ok(c) => Some(c), Err(_) => None }
            };
            let Some(c) = c else { break };
            match c {
                Cmd::Chat(job) => s.pending.push_back(job),
                Cmd::Cancel(who) => s.cancel(who),
                Cmd::Stop => return,
            }
        }
        // With nothing running, queued or being fed the round only waits for a command (above); otherwise it
        // steps the running requests and feeds the prompts being fed.
        if s.act.is_empty() && s.pending.is_empty() && s.pre.is_empty() { continue; }
        // A panic in a decode round would otherwise take the thread down with the requests in flight: the
        // running requests are failed with an error and the model starts over (its state is not trusted).
        if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| s.round())).is_err() {
            crate::say!("gemma4 scheduler: a decode round failed; the running requests ended with an error");
            s.fail_round();
        }
    }
}

struct Sched<'a, 'b> {
    m: Gemma4Model<'a>,
    /// The MTP head (`--mtp-model`), when the server has one: every round drafts for the running requests and
    /// the batch carries their verify pairs.
    mtp: Option<MtpDrafter<'b>>,
    /// The GPU MTP drafter (option B) runs on the card instead: the rounds draft through the model, and no host
    /// drafter or K/V mirror is involved (`mtp` is None then).
    gpu_mtp: bool,
    /// A GPU draft that fails once is reported once; the requests go on without drafts.
    draft_err: bool,
    /// `STRATA_G4_MTP_STATS`: log each request's draft stats when it ends.
    mtp_stats: bool,
    act: Vec<Act>,
    /// Prompts waiting for a free slot.
    pending: VecDeque<Job>,
    /// The admitted prompts being fed a slice per round (the interleave); they join `act` when their last token
    /// has been stepped for its logits.
    pre: Vec<Pre>,
    /// The slots no request holds.
    free: Vec<usize>,
    /// When each slot was last used (`tick`), for the least-recently-used choice.
    last: Vec<u64>,
    /// The projector embeddings of each slot's tokens (None for text/generated tokens): image prompts that share
    /// token IDs but not embeddings must not reuse the slot's KV.
    slot_emb: Vec<Vec<Option<Vec<f32>>>>,
    tick: u64,
    /// The EWMA of the last decode forwards' wall time (`round`), for the prefill budget.
    dec_ms: f64,
    /// The EWMA of the prefill rate in tokens per ms, measured by the feeds themselves; None until the first
    /// feed has run.
    rate: Option<f64>,
}

impl Sched<'_, '_> {
    /// Drop a running request's slot (its client is gone or stopped on a stop string); a queued or being-fed
    /// prompt of the same request is dropped before it joins the running ones.
    fn cancel(&mut self, who: u64) {
        if let Some(i) = self.act.iter().position(|a| a.owner == who && !a.done) {
            let a = self.act.remove(i);
            self.free.push(a.slot);
            self.last[a.slot] = self.tick;
        }
        if let Some(i) = self.pre.iter().position(|p| p.owner == who) {
            let p = self.pre.remove(i);
            self.free.push(p.slot);
            self.last[p.slot] = self.tick;
        }
        self.pending.retain(|j| j.owner != who);
    }

    /// Admit the queued prompts into the free slots: the slot whose tokens the prompt extends the furthest (the
    /// conversation's own slot, when it is free), else the least recently used one. The prompt joins `pre`; the
    /// rounds feed it (`feed`).
    fn admit(&mut self) {
        while let Some(job) = self.pending.front() {
            #[cfg(feature = "cvec")]
            if self.m.has_cvec() {
                let want = job.cvec.unwrap_or_else(crate::cvec::active_enabled);
                if self.m.cvec_kv_on() != want {
                    // The vector setting is model-wide; wait until no request is running or being fed, then
                    // reset the slots (their KV belongs to the old setting).
                    if !self.act.is_empty() || !self.pre.is_empty() { break; }
                    self.m.set_cvec_enabled(want);
                    self.m.reset_all();
                    for e in &mut self.slot_emb { e.clear(); }
                }
            }
            let ids: Vec<u32> = job.seq.iter().map(|(t, _)| *t).collect();
            let Some(&sl) = self.free.iter().max_by_key(|&&sl| {
                (self.reuse_len(sl, &job.seq, &ids).unwrap_or(0), std::cmp::Reverse(self.last[sl]))
            }) else { break };
            let job = self.pending.pop_front().unwrap();
            self.free.retain(|&x| x != sl);
            self.last[sl] = self.tick;
            self.start(sl, job, ids);
        }
        self.tick += 1;
    }

    /// The shared-prefix length of a queued prompt in a slot, or None when the KV cannot be reused: the cached
    /// tokens must be a prefix of the prompt AND their projector embeddings (images/video) must be the same.
    fn reuse_len(&self, sl: usize, seq: &[(u32, Option<Vec<f32>>)], ids: &[u32]) -> Option<usize> {
        let t = self.m.toks(sl);
        if t.len() >= ids.len() || !ids.starts_with(t) { return None; }
        for i in 0..t.len() {
            let new = seq[i].1.as_deref();
            let old = self.slot_emb[sl].get(i).and_then(|e| e.as_deref());
            match (new, old) {
                (None, None) => {}
                (Some(a), Some(b)) if a.len() == b.len() && a.iter().map(|v| v.to_bits()).eq(b.iter().map(|v| v.to_bits())) => {}
                _ => return None,
            }
        }
        Some(t.len())
    }

    /// Admission of one queued prompt: a zero budget and the projector's check answer at once; otherwise the
    /// slot is prepared (the KV reuse of the single-request serve) and the request joins `pre`, whose prompt the
    /// rounds feed a slice at a time (`feed`) instead of here in one go.
    fn start(&mut self, sl: usize, job: Job, ids: Vec<u32>) {
        let t0 = Instant::now();
        // A zero budget ends at once, as `decode_turn` does (`for i in 0..0`).
        if job.n == 0 {
            let _ = job.back.send(Ev::Done { prompt: ids.len(), cached: 0, completion: 0, prefill_s: 0.0, finish: "length" });
            self.free.push(sl);
            return;
        }
        // The KV reuse of the single-request serve: the prompt extends the slot's tokens (with the same
        // embeddings), the shared prefix stays.
        let keep = match self.reuse_len(sl, &job.seq, &ids) {
            Some(k) => k,
            None => { self.m.reset_slot(sl); self.slot_emb[sl].clear(); 0 }
        };
        if let Some((_, Some(e))) = job.seq.iter().find(|(_, e)| e.is_some()) && e.len() != self.m.cfg.n_embd {
            let _ = job.back.send(Ev::Err(format!("projector produces {} features but the text model expects {}", e.len(), self.m.cfg.n_embd)));
            self.free.push(sl);
            return;
        }
        self.slot_emb[sl] = job.seq.iter().map(|(_, e)| e.clone()).collect();
        self.pre.push(Pre { slot: sl, owner: job.owner, prompt: ids.len(), cached: keep, seq: job.seq, fed: keep, t0,
                           smp: job.smp, n: job.n, stop: job.stop, back: job.back });
    }

    /// The prompts being fed: each takes an even slice of the round's prefill budget — the last decode round's
    /// time times `STRATA_G4_PREFILL_SHARE` (default 0.5) at the measured prefill rate, never below one
    /// `STRATA_G4_CHUNK` — so a long prompt takes a bounded slice of the card per round instead of stalling the
    /// decode of the others. When nothing decodes the prompt goes at full speed. The request whose slice reaches
    /// the prompt's last token steps it for its logits (as `prefill_seq_slot` does) and joins `act`; a feed that
    /// fails fails the request and frees its slot.
    fn feed(&mut self) {
        if self.pre.is_empty() { return; }
        let share: f64 = std::env::var("STRATA_G4_PREFILL_SHARE").ok().and_then(|v| v.parse().ok()).unwrap_or(0.5);
        // The floor of a slice: the prefill chunk. A slice far below a chunk costs more in per-call overhead
        // (scratch, dispatches, sync) than in the tokens it carries; the rate EWMA then chases the overhead
        // down and the slices shrink further — the crawl of a prompt that arrives while others decode. The
        // floor keeps every slice worth its call.
        let chunk: usize = std::env::var("STRATA_G4_CHUNK").ok().and_then(|v| v.parse().ok()).unwrap_or(256).max(1);
        // The budget in tokens: `dec_ms` of decode time times the prefill rate, times the share, at least the
        // chunk. Before the first feed has measured a rate the token budget covers the first slice.
        let budget = if self.act.is_empty() {
            usize::MAX
        } else if let Some(rate) = self.rate.filter(|_| self.dec_ms > 0.0) {
            ((self.dec_ms * share.clamp(0.0, 1.0) * rate).round() as usize).max(chunk)
        } else {
            std::env::var("STRATA_G4_PREFILL_BUDGET").ok().and_then(|v| v.parse().ok()).unwrap_or(1024).max(chunk)
        };
        let share = (budget / self.pre.len()).max(1);
        let mut i = 0;
        while i < self.pre.len() {
            let mut p = self.pre.remove(i);
            // This round's tokens: up to `share`, never past the prompt's last token (its logits come from a
            // `step`, not from the feed).
            let last = p.seq.len() - 1;
            let to = (p.fed + share).min(last);
            let seq: Vec<(u32, Option<&[f32]>)> = p.seq[p.fed..to].iter().map(|(t, e)| (*t, e.as_deref())).collect();
            let t0 = Instant::now();
            let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| self.m.prefill_range_slot(p.slot, &seq, 0, seq.len())));
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            // The rate of this slice feeds the EWMA (a slice of zero tokens says nothing).
            if !seq.is_empty() && ms > 0.0 {
                let r = seq.len() as f64 / ms;
                self.rate = Some(self.rate.map_or(r, |old| 0.5 * old + 0.5 * r));
            }
            if !matches!(res, Ok(Ok(()))) {
                self.m.reset_slot(p.slot);
                self.slot_emb[p.slot].clear();
                let _ = p.back.send(Ev::Err("prefill failed".into()));
                self.free.push(p.slot);
                continue;
            }
            p.fed = to;
            if p.fed == last {
                let (id, emb) = (p.seq[last].0, p.seq[last].1.clone());
                let logits = match &emb {
                    Some(e) => self.m.step_embed_opt_slot(p.slot, id, e, true),
                    None => self.m.step_slot(p.slot, id),
                };
                if logits.is_empty() {
                    let _ = p.back.send(Ev::Err("empty prompt".into()));
                    self.free.push(p.slot);
                    continue;
                }
                self.act.push(Act {
                    slot: p.slot, owner: p.owner, prompt: p.prompt, cached: p.cached, out: vec![], smp: p.smp, n: p.n,
                    stop: p.stop, logits: Some(logits), ahead: None, mtp_drafted: 0, mtp_accepted: 0, t_dra: 0.0,
                    prefill_s: p.t0.elapsed().as_secs_f64(), back: p.back, done: false,
                });
                continue;
            }
            self.pre.push(p);
            i += 1;
        }
    }

    /// One decode round over the running requests: each request's sampler picks its token (an accepted draft goes
    /// out for free), and every step — a plain one or a slot's `[next, draft]` verify pair — shares one
    /// `step_rows` forward; the finished requests give their slots back.
    fn round(&mut self) {
        // The rows of the one forward: `(slot, position)` per token, a verify's two rows consecutive per slot.
        let mut rows: Vec<(usize, usize)> = vec![];
        let mut toks: Vec<u32> = vec![];
        // One entry per request that steps this round: its act, its first row, and the draft to verify (None: plain).
        let mut fwd: Vec<(usize, usize, Option<u32>)> = vec![];
        for (i, a) in self.act.iter_mut().enumerate() {
            if a.done { continue; }
            let Some(mut logits) = a.logits.take() else { continue };
            // An accepted draft is already in the caches: it goes out without a forward, and the logits stay
            // those after it (the next round picks from them and drafts again).
            if let Some(d) = a.ahead.take() {
                a.out.push(d);
                if a.stop.contains(&d) { a.finish("stop"); continue; }
                if a.back.send(Ev::Tok(d)).is_err() { a.done = true; continue; }
                if a.out.len() >= a.n { a.finish("length"); continue; }
                a.logits = Some(logits);
                continue;
            }
            let next = if a.smp.is_raw_greedy() { crate::grammar::greedy(&mut a.smp.limit, &mut logits) } else { a.smp.pick(&logits).unwrap_or_else(|_| crate::ops::argmax(&logits)) as u32 };
            if a.stop.contains(&next) { a.finish("stop"); continue; }
            a.out.push(next);
            // A client that left takes no slot: the send fails when its thread is gone.
            if a.back.send(Ev::Tok(next)).is_err() { a.done = true; continue; }
            if a.out.len() >= a.n { a.finish("length"); continue; }
            // Draft the token after `next` and verify the pair in the same forward — only with a head and a raw
            // greedy sampler (a grammar masks the pick and sampling draws, so the draft could miss it), and room
            // for the draft to be emitted plus the step after it, as in `decode_turn`. A draft that is a stop
            // token is dropped. The GPU drafter (option B) drafts through the model when it is on the card.
            let mut draft = None;
            if a.smp.is_raw_greedy() && a.out.len() + 1 < a.n && (self.gpu_mtp || self.mtp.is_some()) {
                let t0 = Instant::now();
                let d = if self.gpu_mtp {
                    match self.m.draft_gpu(a.slot, next) {
                        Ok(d) => Some(d),
                        Err(e) => { if !self.draft_err { crate::say!("gemma4: the GPU MTP draft failed ({e:#}); the requests go on without drafts"); self.draft_err = true; } None }
                    }
                } else if let Some(drafter) = &self.mtp {
                    Some(drafter.propose(&self.m, a.slot, next))
                } else { None };
                a.t_dra += t0.elapsed().as_secs_f64();
                a.mtp_drafted += 1;
                if let Some(d) = d { if !a.stop.contains(&d) { draft = Some(d); } }
            }
            let r0 = rows.len();
            let pos = self.m.toks(a.slot).len();
            rows.push((a.slot, pos));
            toks.push(next);
            if let Some(d) = draft {
                rows.push((a.slot, pos + 1));
                toks.push(d);
            }
            fwd.push((i, r0, draft));
        }
        if !rows.is_empty() {
            let t0 = Instant::now();
            let (mut lgs, hids) = self.m.step_rows(&rows, &toks);
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            // The EWMA of the decode forwards' time: the prefill budget is a share of it (`feed`).
            self.dec_ms = if self.dec_ms > 0.0 { 0.5 * self.dec_ms + 0.5 * ms } else { ms };
            for &(ai, r0, draft) in &fwd {
                let a = &mut self.act[ai];
                match draft {
                    // The draft is accepted iff row 0's greedy pick is it (unconstrained, as in `decode_turn`;
                    // a draft only exists for a raw greedy sampler, so the plain pick is the request's):
                    // on accept the slot keeps `d` and the hidden of its position, and the next round emits `d`
                    // for free; on reject `d` goes back out of the caches and the hidden settles on row 0.
                    Some(d) => {
                        if crate::grammar::greedy(&mut None, &mut lgs[r0]) == d {
                            if self.gpu_mtp { self.m.note_gpu_mtp_accepted(); } else if let Some(drafter) = &self.mtp { drafter.note_accepted(); }
                            a.mtp_accepted += 1;
                            self.m.set_slot_hidden(a.slot, hids[r0 + 1].clone());
                            a.logits = Some(lgs[r0 + 1].clone());
                            a.ahead = Some(d);
                        } else {
                            self.m.rollback_slot(a.slot, 1);
                            self.m.set_slot_hidden(a.slot, hids[r0].clone());
                            a.logits = Some(lgs[r0].clone());
                        }
                    }
                    None => {
                        self.m.set_slot_hidden(a.slot, hids[r0].clone());
                        a.logits = Some(lgs[r0].clone());
                    }
                }
            }
        }
        // The stats of a request that drafted and ended (`STRATA_G4_MTP_STATS=1`): its own counts and the
        // drafter time; the verify shares the batch, so it has no time of its own.
        if self.mtp_stats && (self.mtp.is_some() || self.gpu_mtp) {
            for a in self.act.iter().filter(|a| a.done && a.mtp_drafted > 0) {
                crate::say!("mtp: drafted {}, accepted {} ({:.0}%), drafter {:.0} ms",
                    a.mtp_drafted, a.mtp_accepted, 100.0 * a.mtp_accepted as f64 / a.mtp_drafted as f64, 1000.0 * a.t_dra);
            }
        }
        // The slots of the finished requests go back to the free list.
        let freed: Vec<usize> = self.act.iter().filter(|a| a.done).map(|a| a.slot).collect();
        self.act.retain(|a| !a.done);
        for sl in freed { self.free.push(sl); self.last[sl] = self.tick; }
        // The decode is out: now the prompts being fed take their slice of the round.
        self.feed();
        self.admit();
    }

    /// After a panic in a decode round: the model's state is not trusted, so every slot starts over, and the
    /// running and the being-fed requests end with an error (their clients answer it; the queued prompts are
    /// retried on clean slots). A slot of a finished request is freed as usual.
    fn fail_round(&mut self) {
        self.m.reset_all();
        for e in &mut self.slot_emb { e.clear(); }
        for a in self.act.iter_mut() {
            if !a.done {
                let _ = a.back.send(Ev::Err("a decode step failed".into()));
                a.done = true;
            }
        }
        let mut freed: Vec<usize> = self.act.iter().filter(|a| a.done).map(|a| a.slot).collect();
        self.act.retain(|a| !a.done);
        for p in self.pre.drain(..) {
            let _ = p.back.send(Ev::Err("a decode step failed".into()));
            freed.push(p.slot);
        }
        for sl in freed { self.free.push(sl); self.last[sl] = self.tick; }
    }
}
