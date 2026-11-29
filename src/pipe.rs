//! `inkling pipe`: a line-oriented worker for an external HTTP server.
//!
//! Reads one JSON request per line on stdin, writes JSON events per line on stdout.
//! The caller renders the model's chat template and parses the protocol tokens;
//! this worker only tokenizes, reuses the KV prefix, prefills, and decodes.

use crate::engine::Engine;
use crate::sampler::Sampler;
use crate::session::Session;
use crate::tokenizer::Tokenizer;
use serde_json::{json, Value};
use std::io::{BufRead, Write};

fn emit(out: &mut impl Write, v: &Value) {
    let _ = writeln!(out, "{v}");
    let _ = out.flush();
}

pub fn run(model: &str, ctx: usize) {
    let eng = Engine::load(model, ctx);
    let tk = Tokenizer::load(&eng.g);
    let mut sess = Session::new(&eng, &tk);
    let mut tokens: Vec<u32> = Vec::new();
    let mut out = std::io::stdout();
    emit(&mut out, &json!({"type":"ready","ctx":eng.max_ctx,"model":model}));

    let stdin = std::io::stdin();
    for line in stdin.lock().lines() {
        let Ok(line) = line else { break };
        if line.trim().is_empty() { continue; }
        let req: Value = match serde_json::from_str(&line) {
            Ok(v) => v,
            Err(e) => { emit(&mut out, &json!({"type":"err","msg":format!("bad json: {e}")})); continue; }
        };
        let prompt = req["prompt"].as_str().unwrap_or("");
        let max_tokens = req["max_tokens"].as_u64().unwrap_or(256) as usize;
        let temp = req["temperature"].as_f64().unwrap_or(0.0) as f32;
        let top_p = req["top_p"].as_f64().unwrap_or(1.0) as f32;
        let top_k = req["top_k"].as_u64().unwrap_or(0) as usize;
        let seed = req["seed"].as_u64().unwrap_or(0);

        let toks = tk.encode(prompt, true);
        if toks.is_empty() { emit(&mut out, &json!({"type":"err","msg":"empty prompt"})); continue; }
        if toks.len() + 2 >= eng.max_ctx {
            emit(&mut out, &json!({"type":"err","msg":format!("prompt {} tokens exceeds context {}", toks.len(), eng.max_ctx)}));
            continue;
        }

        // ---- prefix reuse -------------------------------------------------
        let np = sess.n_past;
        let reuse = np > 0 && tokens.len() >= np && toks.len() >= np && toks[..np] == tokens[..np];
        if !reuse {
            sess = Session::new(&eng, &tk);
            tokens.clear();
        }
        let start = sess.n_past;
        let mut suffix: Vec<u32> = toks[start..].to_vec();
        if let Some(p) = sess.pending_token() {
            if suffix.first() == Some(&p) { suffix.remove(0); }
        }
        let first = if suffix.is_empty() {
            sess = Session::new(&eng, &tk);
            tokens.clear();
            sess.prefill(&toks)
        } else {
            sess.prefill(&suffix)
        };
        tokens = toks.clone();

        // ---- decode -------------------------------------------------------
        let mut sampler = Sampler::new(temp, top_k, top_p, eng.softcap, seed);
        let mut gen: Vec<u32> = Vec::new();
        let mut utf8: Vec<u8> = Vec::new();
        let n = sess.generate(first, max_tokens.max(1), &mut sampler, |t| {
            gen.push(t);
            utf8.extend_from_slice(&tk.decode_bytes(t));
            let valid = match std::str::from_utf8(&utf8) { Ok(_) => utf8.len(), Err(e) => e.valid_up_to() };
            if valid > 0 {
                let s = String::from_utf8_lossy(&utf8[..valid]).into_owned();
                utf8.drain(..valid);
                emit(&mut out, &json!({"type":"tok","id":t,"s":s}));
            }
            true
        });
        if !utf8.is_empty() {
            emit(&mut out, &json!({"type":"tok","id":0,"s":String::from_utf8_lossy(&utf8)}));
        }
        tokens.extend_from_slice(&gen);
        let s = sess.stats;
        emit(&mut out, &json!({
            "type":"done",
            "n_past": sess.n_past,
            "prompt_tokens": s.prompt_tokens,
            "gen_tokens": s.gen_tokens,
            "prompt_ms": s.prompt_time.as_secs_f64()*1e3,
            "gen_ms": s.gen_time.as_secs_f64()*1e3,
            "tokens": gen,
            "n": n,
        }));
    }
}
