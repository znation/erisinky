//! A generation session: owns the context (tokens + KV/conv state on the GPU), prefill and decode loops.

use crate::engine::Engine;
use crate::metal::CmdBuf;
use crate::sampler::Sampler;
use crate::tokenizer::Tokenizer;
use objc2_metal::MTLCommandBuffer;
use std::collections::VecDeque;
use std::time::{Duration, Instant};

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

fn ngram_draft(h: &[u32], max: usize) -> Vec<u32> {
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
