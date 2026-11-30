//! A generation session: owns the context (tokens + KV/conv state on the GPU), prefill and decode loops.

use crate::engine::{Engine, EXT};
use crate::metal::CmdBuf;
use crate::sampler::Sampler;
use crate::tokenizer::Tokenizer;
use objc2_metal::MTLCommandBuffer;
use std::collections::VecDeque;
use std::io::{Read, Write};
use std::time::{Duration, Instant};

/// on-disk session snapshot: post-prefill K/V cache + conv state + token buffer, so a long prompt prefills once
const SNAP_MAGIC: [u8; 8] = *b"INKSNP01";
const SNAP_VERSION: u32 = 1;
/// a snapshot is only accepted by the same model, context length and K/V cache width (flags bit 0: --kv8)
const SNAP_FLAG_KV8: u32 = 1;

#[derive(Clone, Copy)]
struct SnapHead {
    flags: u32, model_id: u64, max_ctx: u64, n_past: u64, n_vocab: u64, swa_cap: u64, full_cap: u64,
    swa_bytes: u64, full_bytes: u64, cs_bytes: u64, toks_bytes: u64, logits_bytes: u64, softcap: u32,
}

impl SnapHead {
    const LEN: usize = 8 + 4 + 4 + 11 * 8 + 4 + 4;

    fn write(&self, w: &mut impl Write) -> std::io::Result<()> {
        let mut b = Vec::with_capacity(Self::LEN);
        b.extend_from_slice(&SNAP_MAGIC);
        b.extend_from_slice(&SNAP_VERSION.to_le_bytes());
        b.extend_from_slice(&self.flags.to_le_bytes());
        for x in [self.model_id, self.max_ctx, self.n_past, self.n_vocab, self.swa_cap, self.full_cap,
                  self.swa_bytes, self.full_bytes, self.cs_bytes, self.toks_bytes, self.logits_bytes] {
            b.extend_from_slice(&x.to_le_bytes());
        }
        b.extend_from_slice(&self.softcap.to_le_bytes());
        b.extend_from_slice(&0u32.to_le_bytes());
        debug_assert_eq!(b.len(), Self::LEN);
        w.write_all(&b)
    }

    fn read(r: &mut impl Read) -> std::io::Result<SnapHead> {
        let mut b = [0u8; Self::LEN];
        r.read_exact(&mut b)?;
        if b[..8] != SNAP_MAGIC { return Err(bad("not an inkling session snapshot")); }
        let ver = u32::from_le_bytes(b[8..12].try_into().unwrap());
        if ver != SNAP_VERSION { return Err(bad(&format!("snapshot format version {ver}, this build reads {SNAP_VERSION}"))); }
        let mut at = 16usize;
        let mut u64s = [0u64; 11];
        for x in u64s.iter_mut() {
            *x = u64::from_le_bytes(b[at..at + 8].try_into().unwrap());
            at += 8;
        }
        let softcap = u32::from_le_bytes(b[at..at + 4].try_into().unwrap());
        Ok(SnapHead { flags: u32::from_le_bytes(b[12..16].try_into().unwrap()), model_id: u64s[0], max_ctx: u64s[1], n_past: u64s[2],
                      n_vocab: u64s[3], swa_cap: u64s[4], full_cap: u64s[5], swa_bytes: u64s[6], full_bytes: u64s[7],
                      cs_bytes: u64s[8], toks_bytes: u64s[9], logits_bytes: u64s[10], softcap })
    }
}

fn bad(msg: &str) -> std::io::Error { std::io::Error::new(std::io::ErrorKind::InvalidData, msg) }

pub struct Session<'a> {
    pub eng: &'a Engine,
    pub tk: &'a Tokenizer,
    /// tokens whose K/V and conv state are in the cache
    pub n_past: usize,
    /// a sampled token not yet fed through the model (it becomes the first input of the next step)
    pending: Option<u32>,
    pub stats: Stats,
    pub hist: Vec<u32>,
}

#[derive(Default, Clone, Copy)]
pub struct Stats { pub prompt_tokens: usize, pub prompt_time: Duration, pub gen_tokens: usize, pub gen_time: Duration,
                   /// largest activation buffer (decode arena + prefill arena) any prefill needed, bytes
                   pub peak_scratch: usize }

impl<'a> Session<'a> {
    pub fn new(eng: &'a Engine, tk: &'a Tokenizer) -> Session<'a> {
        eng.reset();
        Session { eng, tk, n_past: 0, pending: None, stats: Stats::default(), hist: Vec::new() }
    }

    pub fn ctx_left(&self) -> usize { self.eng.max_ctx.saturating_sub(self.n_past + 1) }
    /// a sampled token that is emitted but not yet in the KV cache
    pub fn pending_token(&self) -> Option<u32> { self.pending }

    /// Save the post-prefill session state (K/V cache, conv state, token buffer, last logits, n_past and the metadata
    /// needed to reject a mismatched model/context) to `path`. Returns the file size in bytes.
    /// Must be called with an idle GPU and no pending token, i.e. right after a prefill.
    pub fn save_snapshot(&self, path: &str) -> std::io::Result<u64> {
        let eng = self.eng;
        if eng.tier_configured() { return Err(bad("--kv-disk cannot be snapshotted (the cache lives in a temporary file)")); }
        if std::env::var("INK_SPEC").is_ok() { return Err(bad("session snapshots do not capture the speculative (INK_SPEC) conv-state history")); }
        if self.pending.is_some() { return Err(bad("snapshot must be taken right after a prefill, before generation")); }
        if self.n_past == 0 { return Err(bad("nothing has been prefilled")); }
        let (swa_cap, full_cap) = eng.kv_caps();
        let (swa_bytes, full_bytes) = eng.kv_bytes_for(swa_cap, full_cap);
        let h = SnapHead {
            flags: if eng.kv8 { SNAP_FLAG_KV8 } else { 0 },
            model_id: eng.model_id(), max_ctx: eng.max_ctx as u64, n_past: self.n_past as u64, n_vocab: eng.n_vocab as u64,
            swa_cap: swa_cap as u64, full_cap: full_cap as u64, swa_bytes: swa_bytes as u64, full_bytes: full_bytes as u64,
            cs_bytes: eng.cs_bytes() as u64, toks_bytes: ((self.n_past + 1) * 4) as u64, logits_bytes: (eng.n_vocab * 4) as u64,
            softcap: eng.softcap.to_bits(),
        };
        let f = std::fs::File::create(path)?;
        let mut w = std::io::BufWriter::with_capacity(1 << 20, f);
        h.write(&mut w)?;
        eng.save_cs(&mut w)?;
        eng.save_tokens(self.n_past + 1, &mut w)?;
        eng.save_logits(&mut w)?;
        eng.save_kv(&mut w)?;
        w.flush()?;
        Ok(SnapHead::LEN as u64 + h.cs_bytes + h.toks_bytes + h.logits_bytes + h.swa_bytes + h.full_bytes)
    }

    /// Restore a snapshot written by `save_snapshot` and skip the prefill: `n_past`, the K/V cache, the conv state and
    /// the token buffer (including the argmax token at `n_past`) are exactly the post-prefill state.
    /// Rejects a snapshot from a different model, context length or K/V cache width instead of silently using it.
    pub fn load_snapshot(&mut self, path: &str) -> std::io::Result<()> {
        let eng = self.eng;
        if eng.tier_configured() { return Err(bad("--kv-disk cannot restore a session snapshot")); }
        if std::env::var("INK_SPEC").is_ok() { return Err(bad("session snapshots do not capture the speculative (INK_SPEC) conv-state history")); }
        let f = std::fs::File::open(path)?;
        let mut r = std::io::BufReader::with_capacity(1 << 20, f);
        let h = SnapHead::read(&mut r)?;
        if (h.flags & !SNAP_FLAG_KV8) != 0 { return Err(bad("snapshot has unknown flags")); }
        if ((h.flags & SNAP_FLAG_KV8) != 0) != eng.kv8 {
            return Err(bad(if eng.kv8 { "snapshot was written with the fp16 cache, this run uses --kv8" }
                           else { "snapshot was written with --kv8, this run uses the fp16 cache" }));
        }
        if h.model_id != eng.model_id() { return Err(bad("snapshot was written by a different model")); }
        if h.max_ctx != eng.max_ctx as u64 {
            return Err(bad(&format!("snapshot context length {} differs from this run's {}", h.max_ctx, eng.max_ctx)));
        }
        if h.n_vocab != eng.n_vocab as u64 || h.softcap != eng.softcap.to_bits() { return Err(bad("snapshot vocabulary/softcap differs")); }
        let (n_past, swa_cap, full_cap) = (h.n_past as usize, h.swa_cap as usize, h.full_cap as usize);
        if n_past == 0 || n_past + 1 > eng.max_ctx { return Err(bad("snapshot context position out of range")); }
        if swa_cap % 64 != 0 || swa_cap < 64 || swa_cap > EXT || swa_cap < (n_past + 1).min(EXT) {
            return Err(bad(&format!("snapshot sliding-window capacity {swa_cap} is inconsistent")));
        }
        if full_cap % 64 != 0 || full_cap < 64 || full_cap > eng.max_ctx || full_cap < n_past + 1 {
            return Err(bad(&format!("snapshot K/V capacity {full_cap} is inconsistent")));
        }
        let (swa_bytes, full_bytes) = eng.kv_bytes_for(swa_cap, full_cap);
        if h.swa_bytes != swa_bytes as u64 || h.full_bytes != full_bytes as u64
            || h.cs_bytes != eng.cs_bytes() as u64 || h.toks_bytes != ((n_past + 1) * 4) as u64
            || h.logits_bytes != (eng.n_vocab * 4) as u64 {
            return Err(bad("snapshot payload sizes do not match this engine"));
        }
        // a fresh session state: zeroed completion counters and conv state, then the snapshot payload
        eng.reset();
        eng.load_cs(&mut r)?;
        let mut tb = vec![0u8; (n_past + 1) * 4];
        r.read_exact(&mut tb)?;
        let toks: Vec<u32> = tb.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
        eng.set_tokens(0, &toks);
        eng.load_logits(&mut r)?;
        eng.load_kv(&mut r, swa_cap, full_cap)?;
        self.n_past = n_past;
        self.pending = None;
        self.hist = toks[..n_past].to_vec();
        Ok(())
    }

    /// the first token to generate after `load_snapshot` (the argmax the prefill left in the token buffer)
    pub fn restored_first(&self) -> u32 { self.eng.token_at(self.n_past) }

    /// Feed `toks` (preceded by any pending sampled token) through the model in prefill chunks.
    /// Returns the greedy next token (argmax of the last position); logits stay available in the engine.
    pub fn prefill(&mut self, toks: &[u32]) -> u32 {
        let mut all: Vec<u32> = self.pending.take().into_iter().collect();
        all.extend_from_slice(toks);
        assert!(!all.is_empty());
        assert!(self.n_past + all.len() < self.eng.max_ctx, "context full ({} tokens)", self.eng.max_ctx);
        let t0 = Instant::now();
        self.eng.tier_leave(self.n_past);       // (--kv-disk) a prefill attends through the whole cache in memory
        if std::env::var("INK_SCALAR_PREFILL").is_ok() {
            // token-by-token through the decode kernels (diagnostic / M1 fallback for the batched prefill)
            for &t in &all {
                self.eng.set_tokens(self.n_past, &[t]);
                self.eng.gen_reserve(self.n_past);
                self.eng.step(self.n_past, true, true).waitUntilCompleted();
                self.n_past += 1;
            }
            self.stats.prompt_tokens += all.len();
            self.stats.prompt_time += t0.elapsed();
            return self.eng.token_at(self.n_past);
        }
        self.eng.set_tokens(self.n_past, &all);
        let end = self.n_past + all.len();
        self.eng.reserve(end + 1, true);
        self.eng.ensure_batch(all.len().min(self.eng.chunk));
        self.stats.peak_scratch = self.stats.peak_scratch.max(self.eng.mem().1);
        let mut p0 = self.n_past;
        let mut last: Option<CmdBuf> = None;
        while p0 < end {
            let t = (end - p0).min(self.eng.chunk);
            let cb = self.eng.gpu.cmd();
            self.eng.encode_prefill(&cb, p0, t, p0 + t == end, true);
            cb.commit();
            last = Some(cb);
            p0 += t;
        }
        last.unwrap().waitUntilCompleted();
        if std::env::var("INK_WARM_AFTER").is_ok() || !self.eng.hgemm { self.eng.warm(); }
        self.n_past = end;
        self.hist.extend_from_slice(&all);
        self.stats.prompt_tokens += all.len();
        self.stats.prompt_time += t0.elapsed();
        self.eng.token_at(end)
    }

    /// Generate up to `max` tokens after a prefill. `on_token` returns false to stop early.
    /// Greedy decoding is fully pipelined on the GPU: the argmax of step p is the embedding input of step p+1, so the CPU
    /// never sits between steps. Exactly two steps are kept in flight, so the in-flight step always processes the token
    /// just emitted: when generation stops, the context (KV + conv state) is exactly "everything emitted so far".
    /// Sampling reads the logits back each step.
    pub fn generate(&mut self, first: u32, max: usize, sampler: &mut Sampler, mut on_token: impl FnMut(u32) -> bool) -> usize {
        let t0 = Instant::now();
        let eng = self.eng;
        let eos = self.tk.eos;
        eng.release_batch();      // the prefill arena is not needed while generating
        let mut tok = if sampler.greedy() { first } else { sampler.sample(eng.logits()) };
        // M1 has no tensor path: the pipelined decode-step path (q1 attention + batched controllers) is faster
        // and exact. `INK_STEP_DECODE=0` restores the old prefill-per-token path.
        let step_decode = std::env::var("INK_STEP_DECODE").map(|v| v != "0").unwrap_or(!self.eng.hgemm);
        if !step_decode && (std::env::var("INK_PREFILL_DECODE").is_ok() || !self.eng.hgemm) {
            let mut n = 1usize;
            let eos = self.tk.eos;
            let spec = std::env::var("INK_SPEC").is_ok() && sampler.greedy();
            let log = std::env::var("INK_DRAFT_LOG").is_ok();
            let (mut hits, mut tries) = (0usize, 0usize);
            self.hist.push(tok);
            let mut stop = tok == eos || !on_token(tok) || n >= max || self.ctx_left() < 2;
            while !stop {
                if spec {
                    let room = max.saturating_sub(n);
                    if room == 0 { break; }
                    let mut draft = if std::env::var("INK_NO_DRAFT").is_ok() { Vec::new() } else { ngram_draft(&self.hist, std::env::var("INK_SPEC_D").ok().and_then(|v| v.parse().ok()).unwrap_or(4).min(room.saturating_sub(1))) };
                    if draft.len() + 1 > self.ctx_left().saturating_sub(1) {
                        draft.truncate(self.ctx_left().saturating_sub(2));
                    }
                    let t = 1 + draft.len();
                    let mut inputs = Vec::with_capacity(t);
                    inputs.push(tok);
                    inputs.extend_from_slice(&draft);
                    eng.set_tokens(self.n_past, &inputs);
                    eng.gen_reserve(self.n_past + t);
                    eng.ensure_batch(t);
                    let cb = eng.gpu.cmd();
                    eng.encode_prefill(&cb, self.n_past, t, false, false);
                    cb.commit(); cb.waitUntilCompleted();
                    let mut q = 0usize;
                    while q < draft.len() && eng.token_at(self.n_past + q + 1) == draft[q] { q += 1; }
                    let mut outs = Vec::with_capacity(q + 1);
                    for r in 0..=q { outs.push(eng.token_at(self.n_past + r + 1)); }
                    if q < draft.len() { eng.restore_cs(q); }
                    self.n_past += q + 1;
                    for &o in &outs {
                        self.hist.push(o);
                        n += 1;
                        if o == eos || !on_token(o) || n >= max || self.ctx_left() < 2 { stop = true; }
                    }
                    tok = *outs.last().unwrap();
                    if log { tries += draft.len(); hits += q; }
                } else {
                    let draft = if log { ngram(&self.hist) } else { None };
                    eng.set_tokens(self.n_past, &[tok]);
                    eng.gen_reserve(self.n_past);
                    eng.ensure_batch(1);
                    let cb = eng.gpu.cmd();
                    eng.encode_prefill(&cb, self.n_past, 1, true, true);
                    cb.commit(); cb.waitUntilCompleted();
                    self.n_past += 1;
                    tok = eng.token_at(self.n_past);
                    self.hist.push(tok);
                    if let Some(d) = draft { tries += 1; if d == tok { hits += 1; } }
                    n += 1;
                    stop = tok == eos || !on_token(tok) || n >= max || self.ctx_left() < 2;
                }
            }
            if log { eprintln!("[inkling] ngram draft {hits}/{tries}"); }
            if let Ok(path) = std::env::var("INK_DUMP_HIST") {
                let mut bytes = Vec::with_capacity(self.hist.len() * 4);
                for t in &self.hist { bytes.extend_from_slice(&t.to_le_bytes()); }
                std::fs::write(path, bytes).ok();
            }
            self.pending = Some(tok);
            self.stats.gen_tokens += n;
            self.stats.gen_time += t0.elapsed();
            return n;
        }
        // INK_SPEC2: n-gram speculation with a two-token verifier shaped like decode (two rows of one sequence through the
        // two-row decode kernels). A check consumes the committed token plus one n-gram draft; if the model's next token
        // is the draft, the check emits two tokens (the draft and the one after it), otherwise it emits one and rolls the
        // conv state back. Exact: the verifier computes the same logits as two ordinary decode steps, so the emitted
        // tokens equal the greedy baseline. Default off.
        if sampler.greedy() && std::env::var("INK_SPEC2").is_ok() {
            let eos = self.tk.eos;
            let log = std::env::var("INK_DRAFT_LOG").is_ok();
            let no_draft = std::env::var("INK_NO_DRAFT").is_ok();
            let (mut checks, mut hits) = (0usize, 0usize);
            let mut n = 1usize;
            // true when the loop stops right after a check whose last emitted token the verifier already consumed
            let mut consumed_last = false;
            self.hist.push(tok);
            let mut stop = tok == eos || !on_token(tok) || n >= max || self.ctx_left() < 3;
            while !stop {
                if self.ctx_left() < 3 { break; }
                let draft = if no_draft { None } else { ngram_draft(&self.hist, 1).first().copied() };
                if let Some(d) = draft {
                    // two-token check: row 0 consumes `tok` at n_past, row 1 the draft at n_past + 1
                    eng.set_tokens(self.n_past, &[tok, d]);
                    eng.gen_reserve(self.n_past + 1);
                    let cb = eng.gpu.cmd();
                    eng.encode_verify2(&cb, [self.n_past, self.n_past + 1], true);
                    cb.commit(); cb.waitUntilCompleted();
                    let a1 = eng.token_at(self.n_past + 1);
                    let a2v = eng.token_at(self.n_past + 2);
                    if std::env::var("INK_SPEC2_TRACE").is_ok() {
                        eprintln!("[spec2] p={} tok={} d={} a1={} a2={}", self.n_past, tok, d, a1, a2v);
                    }
                    checks += 1;
                    if a1 == d {
                        // the draft is the model's own next token: emit it and the token the verifier produced after it
                        hits += 1;
                        let a2 = eng.token_at(self.n_past + 2);
                        self.n_past += 2;
                        self.hist.push(d); self.hist.push(a2);
                        tok = a2;
                        n += 1;
                        if d == eos || !on_token(d) || n >= max { stop = true; consumed_last = true; }
                        if !stop {
                            n += 1;
                            if a2 == eos || !on_token(a2) || n >= max || self.ctx_left() < 3 { stop = true; }
                        }
                    } else {
                        // Rejected: put the conv state back to "after the committed token" (history row 0, recorded by the
                        // verifier's epilogues). K/V at pos+1 is stale but the next check/step overwrites it before reading
                        // (a sliding-window ring slot is only read once the position it held has left the window).
                        eng.restore_cs(0);
                        self.n_past += 1;
                        self.hist.push(a1);
                        tok = a1;
                        n += 1;
                        if a1 == eos || !on_token(a1) || n >= max || self.ctx_left() < 3 { stop = true; }
                    }
                } else {
                    // no draft available: an ordinary single step (the baseline kernel path)
                    eng.set_tokens(self.n_past, &[tok]);
                    eng.gen_reserve(self.n_past);
                    eng.step(self.n_past, true, true).waitUntilCompleted();
                    self.n_past += 1;
                    tok = eng.token_at(self.n_past);
                    self.hist.push(tok);
                    n += 1;
                    stop = tok == eos || !on_token(tok) || n >= max || self.ctx_left() < 3;
                }
            }
            if log { eprintln!("[inkling] spec2 checks {checks} accepted {hits} ({:.2}/check) emitted {n}", if checks > 0 { hits as f64 / checks as f64 } else { 0.0 }); }
            if let Ok(path) = std::env::var("INK_DUMP_HIST") {
                let mut bytes = Vec::with_capacity(self.hist.len() * 4);
                for t in &self.hist { bytes.extend_from_slice(&t.to_le_bytes()); }
                std::fs::write(path, bytes).ok();
            }
            self.pending = if consumed_last { None } else { Some(tok) };
            self.stats.gen_tokens += n;
            self.stats.gen_time += t0.elapsed();
            return n;
        }
        let mut n = 1usize;
        let mut stop = tok == eos || !on_token(tok) || n >= max || self.ctx_left() < 2;
        if sampler.greedy() {
            if stop { self.pending = Some(tok); }
            else {
                eng.set_tokens(self.n_past, &[tok]);
                let mut inflight: VecDeque<(usize, CmdBuf)> = VecDeque::new();
                let step = |pos: usize| (pos, eng.step(pos, true, true));
                eng.gen_reserve(self.n_past);
                inflight.push_back(step(self.n_past));
                loop {
                    if inflight.len() < 2 {
                        let pos = inflight.back().unwrap().0 + 1;
                        if pos >= eng.gen_capacity() {
                            // the K/V buffers must grow (or, with --kv-disk, be re-sized): nothing may be in flight meanwhile
                            for (_, cb) in inflight.iter() { cb.waitUntilCompleted(); }
                            eng.gen_reserve(pos);
                        }
                        inflight.push_back(step(pos));
                    }
                    let (pos, cb) = inflight.pop_front().unwrap();
                    cb.waitUntilCompleted();
                    self.n_past = pos + 1;
                    tok = eng.token_at(pos + 1);
                    n += 1;
                    stop = tok == eos || !on_token(tok) || n >= max || self.ctx_left() < 3;
                    if stop {
                        // the remaining in-flight step consumes `tok` (a real token): keep it in the context
                        match inflight.pop_front() {
                            Some((p2, cb2)) => { cb2.waitUntilCompleted(); self.n_past = p2 + 1; self.pending = None; }
                            None => self.pending = Some(tok),
                        }
                        break;
                    }
                }
            }
        } else {
            while !stop {
                eng.set_tokens(self.n_past, &[tok]);
                eng.gen_reserve(self.n_past);
                eng.step(self.n_past, true, false).waitUntilCompleted();
                self.n_past += 1;
                tok = sampler.sample(eng.logits());
                n += 1;
                stop = tok == eos || !on_token(tok) || n >= max || self.ctx_left() < 2;
            }
            self.pending = Some(tok);
        }
        self.stats.gen_tokens += n;
        self.stats.gen_time += t0.elapsed();
        n
    }
}

/// Streams model output: hides protocol tokens, dims the reasoning, emits valid UTF-8 only.
pub struct Renderer { buf: Vec<u8>, pub thinking: bool, pub show_thinking: bool, pub raw: bool, think_note: bool }

impl Renderer {
    pub fn new(show_thinking: bool, raw: bool) -> Renderer { Renderer { buf: Vec::new(), thinking: false, show_thinking, raw, think_note: false } }

    pub fn push(&mut self, tk: &Tokenizer, t: u32, out: &mut impl std::io::Write) {
        if self.raw { self.emit(&tk.decode_bytes(t), out); return; }
        if tk.is_special(t) {
            let s = String::from_utf8_lossy(&tk.decode_bytes(t)).to_string();
            match s.as_str() {
                "<|content_thinking|>" => {
                    self.thinking = true;
                    if self.show_thinking { let _ = write!(out, "\x1b[2m"); } else if !self.think_note { let _ = write!(out, "\x1b[2m(thinking…)\x1b[0m "); self.think_note = true; }
                }
                "<|content_text|>" => { self.thinking = false; }
                "<|end_message|>" => { if self.thinking && self.show_thinking { let _ = write!(out, "\x1b[0m\n\n"); } self.thinking = false; }
                "<|message_model|>" | "<|content_model_end_sampling|>" => {}
                _ => { let _ = write!(out, "{s}"); }
            }
            let _ = out.flush();
            return;
        }
        if self.thinking && !self.show_thinking { return; }
        self.emit(&tk.decode_bytes(t), out);
    }

    fn emit(&mut self, bytes: &[u8], out: &mut impl std::io::Write) {
        self.buf.extend_from_slice(bytes);
        let valid = match std::str::from_utf8(&self.buf) { Ok(_) => self.buf.len(), Err(e) => e.valid_up_to() };
        if valid > 0 {
            let _ = out.write_all(&self.buf[..valid]);
            let _ = out.flush();
            self.buf.drain(..valid);
        }
        if self.buf.len() > 8 { self.buf.clear(); }
    }

    pub fn end(&mut self, out: &mut impl std::io::Write) {
        if self.thinking && self.show_thinking { let _ = write!(out, "\x1b[0m"); }
        let _ = out.flush();
    }
}

fn ngram(h: &[u32]) -> Option<u32> {
    ngram_draft(h, 1).first().copied()
}

pub(crate) fn ngram_draft(h: &[u32], max: usize) -> Vec<u32> {
    if max == 0 { return Vec::new(); }
    for l in (2..=16).rev() {
        if h.len() <= l { continue; }
        let suf = &h[h.len() - l..];
        for i in (0..h.len() - l).rev() {
            if &h[i..i + l] == suf && i + l < h.len() {
                let e = (i + l + max).min(h.len());
                return h[i + l..e].to_vec();
            }
        }
    }
    Vec::new()
}
