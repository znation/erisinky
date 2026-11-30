use inkling::batch::{self, BatchEngine, SampleCfg};
use inkling::engine::{self, Engine};
use inkling::{kv256k, kv_probe, kv_share, metal, offload, persona};
use inkling::multistream::{MsAdapter, MsEngine, MsSamplerCfg, CH_AGENT_IN, CH_USER_IN};
use inkling::sampler::Sampler;
use inkling::server;
use inkling::session::{Renderer, Session};
use inkling::tokenizer::Tokenizer;
use objc2_metal::{MTLBuffer, MTLCommandBuffer};
use std::collections::VecDeque;
use std::io::{BufRead, Write};

const DEFAULT_MODEL: &str = "~/.lmstudio/models/lmstudio-community/Inkling-2-Mini-GGUF/Inkling-2-Mini-Q4_K_M.gguf";
const DEFAULT_ADAPTER: &str = "/Users/eris/Documents/Programming/Projects/inkling-multistream/checkpoints/native_ms_v5_selfplay_rl_best.imsa";

const USAGE: &str = "inkling - a hand-fused Metal inference engine for Thinking Machines Inkling 2 Mini

usage: inkling <command> [options]

commands:
  chat              interactive multi-turn chat (KV cache reused across turns)
  run -p TEXT       one prompt, streamed
  multistream       run 7-channel Multi-Stream inference with an .imsa adapter (-a PATH -p TEXT)
  serve             OpenAI-compatible HTTP server (--host H --port P --alias NAME --lanes N --cache-mib M)
  persona-serve     launch single-stream Dual-Persona (Eris <-> Ziz) Option B LoRA Chat WebUI
  persona-check     verify Option B Dual-Persona prefill/decode parity and sample speed
  batch             high-throughput parallel batch generation (-b N, -p TEXT or --prompts FILE)
  bench             greedy prefill + decode benchmark
  spec              DSpark speculative decoding (draft/verify, greedy; --draft PATH, --check vs baseline)
  tapsdump          dev: capture (token, 4 DSpark taps) per position for draft retraining (-f FILE, -n N, -r OUT.bin)
  bench-batch       parallel batched decode throughput sweep (-b N or -b 1,8,32,64,128,256)
  check --ref P     compare logits against a llama.cpp reference dump (tools/ref_logits)
  check-batch --ref P  verify batched decode (independent & shared-prefix) against single-stream & ref

options:
  -m, --model PATH  GGUF file (default: LM Studio's Inkling-2-Mini Q4_K_M)
  -a, --adapter PATH  .imsa Multi-Stream adapter file (multistream)
  --port N          HTTP port (serve; default 8765)
  --lanes N         sequences decoded together in batched steps (serve; default 1)
  --alias NAME      model name announced by serve (repeatable; default Inkling-2-Mini)
  --cache-mib N     conversation KV cache for serve (default 8192)
  --host H          bind address for serve (default 127.0.0.1)
  --default-effort E  reasoning effort for serve requests without one (default high)
  --ticks N         max ticks for multistream CLI (default 96)
  --max-kv N        max non-silent KV keys for multistream (default 4096)
  --silence-penalty F  logit penalty subtracted from <|silence|> (default 0.0)
  --interrupt TEXT  schedule a mid-stream user_input interrupt (multistream CLI)
  --interrupt-at T  tick to inject --interrupt (default 14)
  --peer-kv STR     auto-peer key=val list (e.g. 'code_18=831', multistream CLI)
  -p, --prompt TEXT prompt text (run/bench/batch/multistream)  -f FILE  read the prompt from a file
  --prompts FILE    file with one prompt per line (batch / bench-batch independent mode)
  -b, --batch N     batch size or comma-separated sweep (e.g. -b 256 or -b 1,16,64,128,256)
  --shared          share prompt prefix KV cache across streams (batch/bench-batch/prof-batch)
  --independent     give each stream its own independent KV cache (bench-batch/prof-batch)
  -n N              max new tokens (default 2048, bench 128)
  -c, --ctx N       context length (default 16384)
  --effort E        reasoning effort: none|minimal|low|medium|high|xhigh|<0..0.99> (default high)
  --system TEXT     system prompt
  --temp T          temperature (default 1.0; 0 = greedy, fully GPU-pipelined)
  --top-p P, --top-k K, --seed S
  --greedy          same as --temp 0
  --hide-thinking   do not print the reasoning stream
  --kv-disk         keep only half of the (exact) K/V cache in memory while generating; the older half lives in a
                    temporary file and is read back for every token (slower generation)
  --kv8             8-bit K/V cache: half the cache memory, NOT exact (the default fp16 cache is)
  --max-mem GB      hard cap on batch working GPU memory in GiB (default: safe auto <= 10 GiB)
  --raw             do not apply the chat template; print special tokens";

struct Opts {
    model: String, prompt: String, n: usize, ctx: usize, raw: bool, effort: String, reference: String, quiet: bool, stop: usize,
    system: String, temp: f32, top_p: f32, top_k: usize, seed: u64, hide_thinking: bool, n_set: bool,
    batch: String, prompts_file: String, shared: bool, independent: bool, max_mem: Option<f64>,
    adapter: String, adapter_set: bool, port: u16, ticks: usize, max_kv: usize, silence_penalty: f32,
    interrupt: String, interrupt_at: u32, peer_kv: String, temp_set: bool,
    host: String, aliases: Vec<String>, lanes: usize, cache_mib: usize, default_effort: String, ctx_set: bool,
    draft: String,
    eris: String, ziz: String, webui: String, contexts: String, policy: String, subtest: String,
    kv_bits: u32, topk_pages: usize,
}

fn parse() -> (String, Opts) {
    let mut args = std::env::args().skip(1);
    let cmd = args.next().unwrap_or_else(|| "help".into());
    let home = std::env::var("HOME").unwrap_or_default();
    let mut o = Opts { model: DEFAULT_MODEL.replace('~', &home), prompt: "Write a haiku about the ocean.".into(), n: 2048, ctx: 16384,
                       raw: false, effort: "high".into(), reference: String::new(), quiet: false, stop: 1, system: String::new(),
                       temp: 1.0, top_p: 0.95, top_k: 64, seed: 0, hide_thinking: false, n_set: false,
                       batch: "64".into(), prompts_file: String::new(), shared: false, independent: false, max_mem: None,
                       adapter: DEFAULT_ADAPTER.into(), adapter_set: false, port: 8765, ticks: 96, max_kv: 4096, silence_penalty: 0.0,
                       interrupt: String::new(), interrupt_at: 14, peer_kv: String::new(), temp_set: false,
                       host: "127.0.0.1".into(), aliases: Vec::new(), lanes: 1, cache_mib: 8192, default_effort: "high".into(), ctx_set: false,
                       draft: "draft/dspark-Inkling-2-Mini-Q8_0.gguf".into(),
                       eris: "/Users/eris/Documents/Programming/Projects/ErisLLM/inkling2/runs/eris/pass3_think/adapter_final.ilora".into(),
                       ziz: "/Users/eris/Documents/Programming/Projects/ErisLLM/inkling2/runs/zizzyinky/run1/adapter_best.ilora".into(),
                       webui: "/Users/eris/Documents/Programming/Projects/ErisLLM/inkling2/webui/index.html".into(),
                       contexts: "/Users/eris/Documents/Programming/Projects/ErisLLM/data/dataset/contexts.json".into(),
                       policy: "sweep".into(), subtest: "all".into(), kv_bits: 4, topk_pages: 64 };
    while let Some(a) = args.next() {
        let mut v = || args.next().unwrap_or_else(|| { eprintln!("missing value for {a}"); std::process::exit(2) });
        match a.as_str() {
            "-m" | "--model" => o.model = v(),
            "-a" | "--adapter" => { o.adapter = v(); o.adapter_set = true; }
            "--eris" => o.eris = v(),
            "--ziz" => o.ziz = v(),
            "--webui" => o.webui = v(),
            "--contexts" => o.contexts = v(),
            "--policy" => o.policy = v(),
            "--subtest" => o.subtest = v(),
            "--kv-bits" => o.kv_bits = v().parse().expect("kv-bits"),
            "--topk-pages" => o.topk_pages = v().parse().expect("topk-pages"),
            "--port" => o.port = v().parse().expect("port"),
            "--ticks" => o.ticks = v().parse().expect("ticks"),
            "--max-kv" => o.max_kv = v().parse().expect("max-kv"),
            "--silence-penalty" => o.silence_penalty = v().parse().expect("silence-penalty"),
            "--interrupt" => o.interrupt = v(),
            "--interrupt-at" => o.interrupt_at = v().parse().expect("interrupt-at"),
            "--peer-kv" => o.peer_kv = v(),
            "-p" | "--prompt" => o.prompt = v(),
            "-f" | "--file" => o.prompt = std::fs::read_to_string(v()).expect("read prompt file"),
            "--prompts" => o.prompts_file = v(),
            "-b" | "--batch" => o.batch = v(),
            "--shared" => o.shared = true,
            "--independent" => o.independent = true,
            "--max-mem" => o.max_mem = Some(v().parse().expect("max-mem GiB")),
            "-n" => { o.n = v().parse().unwrap(); o.n_set = true; }
            "-c" | "--ctx" => { o.ctx = v().parse::<usize>().unwrap().div_ceil(64) * 64; o.ctx_set = true; }
            "--draft" => o.draft = v(),
            "--host" => o.host = v(),
            "--alias" => o.aliases.push(v()),
            "--lanes" => o.lanes = v().parse().expect("lanes"),
            "--cache-mib" => o.cache_mib = v().parse().expect("cache-mib"),
            "--default-effort" => o.default_effort = v(),
            "--raw" => o.raw = true,
            "--kv8" => engine::KV8.store(true, std::sync::atomic::Ordering::Relaxed),
            "--kv-disk" => engine::KV_DISK.store(true, std::sync::atomic::Ordering::Relaxed),
            "--effort" => o.effort = v(),
            "--system" => o.system = v(),
            "--temp" => { o.temp = v().parse().unwrap(); o.temp_set = true; }
            "--top-p" => o.top_p = v().parse().unwrap(),
            "--top-k" => o.top_k = v().parse().unwrap(),
            "--seed" => o.seed = v().parse().unwrap(),
            "--greedy" => { o.temp = 0.0; o.temp_set = true; }
            "--hide-thinking" => o.hide_thinking = true,
            "--ref" => o.reference = v(),
            "-q" => o.quiet = true,
            "--stop" => o.stop = v().parse().unwrap(),
            "-h" | "--help" => { println!("{USAGE}"); std::process::exit(0) }
            _ => { eprintln!("unknown option {a}\n\n{USAGE}"); std::process::exit(2) }
        }
    }
    if o.seed == 0 { o.seed = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos() as u64; }
    (cmd, o)
}

/// reasoning effort as rendered by the GGUF chat template
fn effort_str(e: &str) -> String {
    let v = match e.trim() {
        "none" => 0.0, "minimal" => 0.1, "low" => 0.2, "medium" => 0.7, "high" => 0.9, "xhigh" | "max" => 0.99,
        x => x.parse::<f64>().unwrap_or(0.9).clamp(0.0, 0.99),
    };
    if v == 0.0 { "0".into() } else { format!("{v}") }
}

fn first_turn(o: &Opts, user: &str) -> String {
    let mut s = String::new();
    if !o.system.is_empty() { s += &format!("<|message_system|><|content_text|>{}<|end_message|>", o.system); }
    s += &format!("<|message_system|><|content_text|>Thinking effort level: {}<|end_message|>", effort_str(&o.effort));
    s += &format!("<|message_user|><|content_text|>{user}<|end_message|>");
    s
}

fn softcap(x: f32, c: f32) -> f32 { if c > 0.0 { c * (x / c).tanh() } else { x } }

fn run(o: &Opts) {
    let eng = Engine::load(&o.model, o.ctx);
    let tk = Tokenizer::load(&eng.g);
    if std::env::var("INK_KV_PREALLOC").is_ok() { eng.reserve(o.ctx, false); }     // dev: no cache growth (to compare against)
    let mut sess = Session::new(&eng, &tk);
    let mut sampler = Sampler::new(o.temp, o.top_k, o.top_p, eng.softcap, o.seed);
    let text = if o.raw { o.prompt.clone() } else { first_turn(o, &o.prompt) };
    let toks = tk.encode(&text, true);
    eng.prepare(toks.len(), toks.len());       // working memory for this prompt, mapped before the prefill starts
    let first = sess.prefill(&toks);
    let mut out = std::io::stdout();
    let mut r = Renderer::new(!o.hide_thinking, o.raw);
    sess.generate(first, o.n, &mut sampler, |t| { if !o.quiet { r.push(&tk, t, &mut out); } true });
    r.end(&mut out);
    let s = sess.stats;
    eprintln!("\n[inkling] prompt {} tok @ {:.1} tok/s | generated {} tok @ {:.2} tok/s{} | {} at {} tokens",
              s.prompt_tokens, s.prompt_tokens as f64 / s.prompt_time.as_secs_f64(), s.gen_tokens, s.gen_tokens as f64 / s.gen_time.as_secs_f64(),
              if sampler.greedy() { " (greedy)" } else { "" }, kv_note(&eng, sess.n_past), sess.n_past);
}

fn chat(o: &Opts) {
    let eng = Engine::load(&o.model, o.ctx);
    let tk = Tokenizer::load(&eng.g);
    let mut sess = Session::new(&eng, &tk);
    let mut sampler = Sampler::new(o.temp, o.top_k, o.top_p, eng.softcap, o.seed);
    let stdin = std::io::stdin();
    let mut out = std::io::stdout();
    eprintln!("[inkling] chat ready (effort {}, {}). empty line or Ctrl-D to quit, /reset to clear the context.",
              o.effort, if sampler.greedy() { "greedy".to_string() } else { format!("temp {}", o.temp) });
    let mut turn = 0;
    loop {
        print!("\n\x1b[1m> \x1b[0m"); out.flush().ok();
        let mut line = String::new();
        if stdin.lock().read_line(&mut line).unwrap_or(0) == 0 { break; }
        let line = line.trim_end_matches(['\n', '\r']).to_string();
        if line.trim().is_empty() { break; }
        if line.trim() == "/reset" { sess = Session::new(&eng, &tk); turn = 0; eprintln!("[context cleared]"); continue; }
        let text = if turn == 0 { first_turn(o, &line) } else { format!("<|message_user|><|content_text|>{line}<|end_message|>") };
        turn += 1;
        let before = sess.stats;
        let toks = tk.encode(&text, true);
        if sess.ctx_left() < toks.len() + 64 { eprintln!("[context full: /reset]"); continue; }
        let first = sess.prefill(&toks);
        let mut r = Renderer::new(!o.hide_thinking, o.raw);
        let max = o.n.min(sess.ctx_left().saturating_sub(4));
        sess.generate(first, max, &mut sampler, |t| { r.push(&tk, t, &mut out); true });
        r.end(&mut out);
        let s = sess.stats;
        let (pt, gt) = (s.prompt_tokens - before.prompt_tokens, s.gen_tokens - before.gen_tokens);
        eprintln!("\n\x1b[2m[{pt} prompt tok @ {:.0} tok/s · {gt} tok @ {:.1} tok/s · context {}/{} · {}]\x1b[0m",
                  pt as f64 / (s.prompt_time - before.prompt_time).as_secs_f64(), gt as f64 / (s.gen_time - before.gen_time).as_secs_f64(),
                  sess.n_past, eng.max_ctx, kv_note(&eng, sess.n_past));
    }
}

fn bench(o: &Opts) {
    let eng = Engine::load(&o.model, o.ctx);
    if let Ok(v) = std::env::var("INK_SKIP") { eng.skip.set(v.parse().unwrap()); }
    let tk = Tokenizer::load(&eng.g);
    let n = if o.n_set { o.n } else { 128 };
    let text = if o.raw { o.prompt.clone() } else { first_turn(o, &o.prompt) };
    let toks = tk.encode(&text, true);
    let mut sampler = Sampler::new(0.0, 1, 1.0, eng.softcap, 0);
    // warm-up pass (pipelines, page mappings)
    { let mut s = Session::new(&eng, &tk); let f = s.prefill(&toks[..toks.len().min(64)]); s.generate(f, 8, &mut sampler, |_| true); }
    let mut sess = Session::new(&eng, &tk);
    eng.prepare(toks.len(), toks.len());       // as `run` does: working memory allocated and mapped before the clock starts
    let first = sess.prefill(&toks);
    sess.generate(first, n, &mut sampler, |_| true);
    let s = sess.stats;
    println!("prompt {:5} tok: {:8.1} ms  {:7.1} tok/s | decode {:4} tok: {:8.1} ms  {:6.2} tok/s",
             s.prompt_tokens, s.prompt_time.as_secs_f64() * 1e3, s.prompt_tokens as f64 / s.prompt_time.as_secs_f64(),
             s.gen_tokens, s.gen_time.as_secs_f64() * 1e3, s.gen_tokens as f64 / s.gen_time.as_secs_f64());
    println!("memory besides the weights: {} at {} tokens | prefill scratch {:.0} MiB while prefilling, {:.1} MiB while generating",
             kv_note(&eng, sess.n_past), sess.n_past, s.peak_scratch as f64 / 1048576.0, eng.mem().1 as f64 / 1048576.0);
    if eng.tier_on() {
        let (rb, rt) = eng.tier_io();
        println!("K/V file: {:.0} MiB read per token, {:.1} GiB/s, {:.1} ms of each token's {:.1} ms", rb as f64 / 1048576.0 / s.gen_tokens as f64,
                 rb as f64 / 1073741824.0 / rt.as_secs_f64(), rt.as_secs_f64() * 1e3 / s.gen_tokens as f64, s.gen_time.as_secs_f64() * 1e3 / s.gen_tokens as f64);
    }
}

fn spec(o: &Opts) {
    use inkling::draft::{Draft, Spec};
    let eng = Engine::load(&o.model, o.ctx);
    if let Ok(v) = std::env::var("INK_SKIP") { eng.skip.set(v.parse().unwrap()); }
    let tk = Tokenizer::load(&eng.g);
    let n = if o.n_set { o.n } else { 64 };
    let text = if o.raw { o.prompt.clone() } else { first_turn(o, &o.prompt) };
    let toks = tk.encode(&text, true);
    let draft = Draft::load(&eng, &o.draft, o.ctx);
    let mut sp = Spec::new(&eng, draft);
    eng.prepare(toks.len(), toks.len());
    let t0 = std::time::Instant::now();
    sp.prefill_prompt(&toks);
    let t_prompt = t0.elapsed();
    let out = sp.generate(n);
    println!("prompt {:5} tok: {:8.1} ms  {:7.1} tok/s | spec decode {:4} tok: {:8.1} ms  {:6.2} tok/s",
             toks.len(), t_prompt.as_secs_f64() * 1e3, toks.len() as f64 / t_prompt.as_secs_f64(),
             sp.gen, sp.gen_time.as_secs_f64() * 1e3, sp.gen as f64 / sp.gen_time.as_secs_f64());
    println!("draft: {}/{} accepted ({:.0}%), mean accepted per round {:.2}, {} rounds | draft {:.1} ms/round, verify {:.1} ms/round",
             sp.n_acc, sp.n_draft, 100.0 * sp.n_acc as f64 / sp.n_draft as f64,
             sp.n_acc as f64 / sp.n_rounds as f64, sp.n_rounds,
             sp.draft_time.as_secs_f64() * 1e3 / sp.n_rounds as f64, sp.verify_time.as_secs_f64() * 1e3 / sp.n_rounds as f64);
    if sp.n_tok > 0 {
        println!("draft per-token match: {}/{} = {:.2}% (training-eval metric)", sp.n_tok_match, sp.n_tok, 100.0 * sp.n_tok_match as f64 / sp.n_tok as f64);
    }
    let text_out: Vec<u8> = out.iter().flat_map(|&t| tk.decode_bytes(t)).collect();
    println!("---");
    println!("{}", String::from_utf8_lossy(&text_out));
    if std::env::var("INK_CHECK").is_ok() || o.reference == "spec" {
        // correctness: the same greedy run without the drafter must emit the same tokens.
        // use a FRESH engine so the spec run's leftover batch/taps state cannot pollute the baseline.
        let eng2 = Engine::load(&o.model, o.ctx);
        let tk2 = Tokenizer::load(&eng2.g);
        let mut sampler = Sampler::new(0.0, 1, 1.0, eng2.softcap, 0);
        let mut sess = Session::new(&eng2, &tk2);
        let first = sess.prefill(&toks);
        let mut refs = Vec::new();
        sess.generate(first, n, &mut sampler, |t| { refs.push(t); true });
        if std::env::var("INK_SPEC_TOKS").is_ok() {
            eprintln!("[spec-out] {}", out.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(" "));
            eprintln!("[base-out] {}", refs.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(" "));
        }
        let agree = out.iter().zip(&refs).filter(|(a, b)| a == b).count();
        let total = out.len().min(refs.len());
        println!("greedy check: {agree}/{total} tokens identical ({} spec vs {} baseline)", out.len(), refs.len());
        for (i, (a, b)) in out.iter().zip(&refs).enumerate() {
            if a != b { println!("  first mismatch at #{i}: spec {a} vs baseline {b}"); break; }
        }
    }
}

/// the K/V cache as it is held right now (with --kv-disk: the part in memory and the part that is only in the file)
fn kv_note(eng: &Engine, n: usize) -> String {
    let mib = |b: usize| b as f64 / 1048576.0;
    if eng.tier_on() { format!("K/V cache {:.0} MiB in memory + {:.0} MiB on disk (all in memory: {:.0} MiB)", mib(eng.mem().0), mib(eng.kv_disk_bytes(n)), mib(eng.kv_exact_bytes(n))) }
    else { format!("K/V cache {:.0} MiB", mib(eng.mem().0)) }
}
fn check(o: &Opts) {
    let eng = Engine::load(&o.model, o.ctx);
    eng.reserve(o.ctx, false); eng.ensure_batch(eng.chunk);      // dev tool: everything pre-allocated
    let toks: Vec<u32> = std::fs::read_to_string(format!("{}.tokens", o.reference)).unwrap().lines().map(|l| l.trim().parse().unwrap()).collect();
    let raw = std::fs::read(format!("{}.logits", o.reference)).unwrap();
    let nv = eng.n_vocab;
    let reflog: Vec<f32> = raw.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
    // the dump may hold only the last positions (trimmed references): align it to the end of the token list
    assert!(reflog.len() % nv == 0 && reflog.len() <= toks.len() * nv);
    let first_ref = toks.len() - reflog.len() / nv;
    eng.reset();
    eng.set_tokens(0, &toks);
    // --pf N: prefill the first N tokens as one batch, then decode the rest one by one
    let pf: usize = std::env::var("INK_PF").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
    let mut agree = 0;
    let mut worst = 0f32;
    let kv_disk = engine::KV_DISK.load(std::sync::atomic::Ordering::Relaxed);
    let mut bits_hash = 0xcbf29ce484222325u64;       // over the raw bits of every logit of every checked step
    for pos in 0..toks.len() {
        if pf > 0 && pos + 1 < pf { continue; }
        let cb = eng.gpu.cmd();
        if pf > 0 && pos + 1 == pf {
            let mut p0 = 0;
            while p0 < pf {
                let t = (pf - p0).min(eng.chunk);
                let cbp = eng.gpu.cmd();
                eng.encode_prefill(&cbp, p0, t, p0 + t == pf, false);
                cbp.commit();
                cbp.waitUntilCompleted();
                p0 += t;
            }
        } else if kv_disk {
            eng.gen_reserve(pos);
            eng.step(pos, true, false).waitUntilCompleted();
        } else { eng.encode_step(&cb, pos, true, false); }
        cb.commit();
        cb.waitUntilCompleted();
        // dev: INK_KVQ=kbits,vbits rounds the cache as it is written, to measure what a coarser cache would cost
        if let Ok(v) = std::env::var("INK_KVQ") {
            let (kb, vb) = v.split_once(',').map(|(a, b)| (a.parse().unwrap(), b.parse().unwrap())).unwrap();
            if pf > 0 && pos + 1 == pf { eng.kv_quant_sim(0, pf, kb, vb); } else { eng.kv_quant_sim(pos, pos + 1, kb, vb); }
        }
        let lg: Vec<f32> = eng.logits().iter().map(|&x| softcap(x, eng.softcap)).collect();
        for x in eng.logits() { bits_hash = (bits_hash ^ x.to_bits() as u64).wrapping_mul(0x100000001b3); }
        if pos < first_ref { continue; }
        let r = &reflog[(pos - first_ref) * nv..(pos - first_ref + 1) * nv];
        let am = |v: &[f32]| v.iter().enumerate().fold((0, f32::MIN), |b, (i, &x)| if x > b.1 { (i, x) } else { b }).0;
        let (a1, a2) = (am(&lg), am(r));
        let maxdiff = lg.iter().zip(r).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        // KL(ref || ours)
        let lse = |v: &[f32]| { let m = v.iter().cloned().fold(f32::MIN, f32::max); m + v.iter().map(|x| (x - m).exp()).sum::<f32>().ln() };
        let (l1, l2) = (lse(&lg), lse(r));
        let kl: f32 = r.iter().zip(&lg).map(|(b, a)| { let pb = (b - l2).exp(); pb * ((b - l2) - (a - l1)) }).sum();
        if a1 == a2 { agree += 1; }
        worst = worst.max(kl);
        println!("pos {pos:3} tok {:6} argmax ours {a1:6} ref {a2:6} {} maxdiff {maxdiff:.4} KL {kl:.6}", toks[pos], if a1 == a2 { "OK " } else { "XX " });
    }
    println!("argmax agreement {agree}/{} worst KL {worst:.6}", toks.len() - first_ref.max(pf.saturating_sub(1)));
    eprintln!("logit bits hash {bits_hash:016x}");
    if eng.tier_on() {
        let (n, (rb, rt)) = (toks.len(), eng.tier_io());
        eprintln!("disk tier: {:.1} MiB in memory, {:.1} MiB on disk only (all in memory: {:.1} MiB); read {:.0} MiB in {:.0} ms",
                  eng.mem().0 as f64 / 1048576.0, eng.kv_disk_bytes(n) as f64 / 1048576.0, eng.kv_exact_bytes(n) as f64 / 1048576.0, rb as f64 / 1048576.0, rt.as_secs_f64() * 1e3);
    }
}

fn stats(name: &str, v: &[f32]) {
    let n = v.len();
    let s: f64 = v.iter().map(|&x| x as f64).sum();
    println!("{name:>12} [{:9.4} {:9.4} {:9.4} ... {:9.4} {:9.4} {:9.4}] sum = {s:.6}", v[0], v[1], v[2], v[n - 3], v[n - 2], v[n - 1]);
}

fn debug(o: &Opts) {
    let eng = Engine::load(&o.model, o.ctx);
    eng.reserve(o.ctx, false); eng.ensure_batch(eng.chunk);      // dev tool: everything pre-allocated
    let tk = Tokenizer::load(&eng.g);
    let toks = tk.encode(&o.prompt, true);
    eng.reset();
    eng.set_tokens(0, &toks);
    for pos in 0..toks.len() {
        eng.stop.set(if pos + 1 == toks.len() { o.stop } else { usize::MAX });
        let cb = eng.gpu.cmd();
        eng.encode_step(&cb, pos, o.stop == usize::MAX, false);
        cb.commit();
        cb.waitUntilCompleted();
    }
    let ar = eng.ar;
    stats("x0", &eng.arena(0, engine::E));
    stats("inp0", &eng.arena(ar.inp[0], engine::E));
    stats("q", &eng.arena(ar.q, 3072));
    stats("k", &eng.arena(ar.k, 1024));
    stats("v", &eng.arena(ar.v, 1024));
    stats("rel", &eng.arena(ar.rel, 384));
    stats("sink", &eng.arena(ar.sink, 24));
    stats("attn_g", &eng.arena(ar.attn_g, 3072));
    stats("ffn_inp", &eng.arena(engine::Arena::vec(eng.last_mid.get()), engine::E));
    stats("fin", &eng.arena(ar.fin, engine::E));
    stats("rlog", &eng.arena(ar.rlog, 128));
    stats("sel", &eng.arena(ar.sel, 16));
    stats("act", &eng.arena(ar.act, 8 * 1152));
    stats("l_out", &eng.arena(engine::Arena::vec(eng.last_out.get()), engine::E));
}

fn prof(o: &Opts) {
    let eng = Engine::load(&o.model, o.ctx);
    eng.reserve(o.ctx, false); eng.ensure_batch(eng.chunk);      // dev tool: everything pre-allocated
    eng.reset();
    let vary = std::env::var("INK_VARY").is_ok();
    let toks: Vec<u32> = (0..o.ctx.min(4096)).map(|i| if vary { ((i as u64 * 2654435761u64) % 150000) as u32 + 1000 } else { 1000 }).collect();
    eng.set_tokens(0, &toks);
    let pos = o.n.min(o.ctx - 64);   // profile at this context position
    let time = |skip: u32, reps: usize| -> f64 {
        eng.skip.set(skip);
        let mut ts = Vec::new();
        let cbs: Vec<_> = (0..reps).map(|r| { let cb = eng.gpu.cmd(); eng.encode_step(&cb, if vary { pos + r } else { pos }, true, false); cb.commit(); cb }).collect();
        for cb in &cbs { cb.waitUntilCompleted(); ts.push(cb.GPUEndTime() - cb.GPUStartTime()); }
        ts.sort_by(|a, b| a.partial_cmp(b).unwrap());
        ts[reps / 2] * 1e3
    };
    time(0, 5);
    let base = time(0, 15);
    println!("full step at pos {pos}: {base:.3} ms GPU ({:.1} tok/s)", 1e3 / base);
    let mut tot = 0.0;
    for (c, name) in engine::CLS_NAMES.iter().enumerate() {
        let t = time(1 << c, 9);
        tot += base - t;
        println!("  {name:>11}: {:7.3} ms ({:5.1}%)", base - t, (base - t) / base * 100.0);
    }
    let rest = time(u32::MAX, 9);
    println!("  everything skipped: {rest:.3} ms | sum of classes {tot:.3} ms");
}

fn prof_pf(o: &Opts) {
    let eng = Engine::load(&o.model, o.ctx);
    eng.reserve(o.ctx, false); eng.ensure_batch(eng.chunk);      // dev tool: everything pre-allocated
    eng.reset();
    eng.set_tokens(0, &(0..8192).map(|i| 1000 + (i * 7) % 5000).collect::<Vec<u32>>());
    if o.prompt.len() > 500 {
        let tk = Tokenizer::load(&eng.g);
        let pt = tk.encode(&first_turn(o, &o.prompt), true);
        println!("using prompt ({} tokens)", pt.len());
        eng.set_tokens(0, &pt);
    }
    eng.tail.set(false);      // profile full layers (the MoE classes re-use the routing of the last layer)
    let t = eng.chunk;
    let p0 = o.n.min(o.ctx - t);
    // fill the cache up to p0 so attention sees a realistic context
    let mut q = 0;
    while q < p0 { let n = (p0 - q).min(t); let cb = eng.gpu.cmd(); eng.encode_prefill(&cb, q, n, false, false); cb.commit(); cb.waitUntilCompleted(); q += n; }
    let once = |skip: u32| -> f64 {
        eng.skip.set(skip);
        let cb = eng.gpu.cmd();
        eng.encode_prefill(&cb, p0, t, true, true);
        cb.commit(); cb.waitUntilCompleted();
        (cb.GPUEndTime() - cb.GPUStartTime()) * 1e3
    };
    once(0); once(0);
    let med = |mut v: Vec<f64>| { v.sort_by(|a, b| a.partial_cmp(b).unwrap()); v[v.len() / 2] };
    let base = med((0..5).map(|_| once(0)).collect());
    println!("prefill chunk of {t} tokens at p0={p0}: {base:.1} ms ({:.0} tok/s)", t as f64 / base * 1e3);
    { let tl = eng.moe_tiles(); let s: u32 = tl.iter().flatten().sum();
      println!("  last-layer MoE tiles: {} of 8 simdgroups, {} of 4; assignments {s}, 16-token slots used {}", tl[0].len(), tl[1].len(),
               tl.iter().flatten().map(|&c| c.div_ceil(16)).sum::<u32>() * 16); }
    // isolation: run only one class (buffers keep realistic contents, incl. MoE routing, from the full pass)
    let mut tot = 0.0;
    for (c, name) in engine::CLS_NAMES.iter().enumerate() {
        once(0);
        let d = med((0..3).map(|_| once(!(1u32 << c) & !(1 << 21))).collect());
        let empty = med((0..3).map(|_| once(u32::MAX)).collect());
        let d = d - empty;
        tot += d;
        if d > 0.3 { println!("  {name:>11}: {d:8.2} ms ({:5.1}%)", d / base * 100.0); }
    }
    println!("  sum of isolated classes: {tot:.1} ms");
}

/// dev: greedy-generate and log tokens + per-layer expert routing of every step (for speculation analysis)
fn routes(o: &Opts) {
    let eng = Engine::load(&o.model, o.ctx);
    eng.reserve(o.ctx, false); eng.ensure_batch(eng.chunk);      // dev tool: everything pre-allocated
    let tk = Tokenizer::load(&eng.g);
    let text = if o.raw { o.prompt.clone() } else { first_turn(o, &o.prompt) };
    let prompt = tk.encode(&text, true);
    let mut sess = Session::new(&eng, &tk);
    let mut tok = sess.prefill(&prompt);
    let mut out = String::new();
    for t in &prompt { out += &format!("P {t}\n"); }
    for _ in 0..o.n {
        let pos = sess.n_past;
        eng.set_tokens(pos, &[tok]);
        let cb = eng.gpu.cmd();
        eng.encode_step(&cb, pos, true, true);
        cb.commit(); cb.waitUntilCompleted();
        sess.n_past += 1;
        let r = eng.routes();
        out += &format!("G {tok} {}\n", r.iter().map(|x| x.iter().map(|e| e.to_string()).collect::<Vec<_>>().join(",")).collect::<Vec<_>>().join(";"));
        tok = eng.token_at(pos + 1);
        if tok == tk.eos { break; }
    }
    std::fs::write(&o.reference, out).unwrap();
}

/// dev: compare the batched verify prefill's per-row argmax against sequential single-token
/// decodes on the SAME continuation. Isolates which verify rows diverge from greedy (M8).
fn vdiag(o: &Opts) {
    use inkling::draft::{DE, VPAD};
    let mk = |tag: &str| {
        let eng = Engine::load(&o.model, o.ctx);
        eng.reserve(o.ctx, false);
        eng.ensure_batch(512);
        let tk = Tokenizer::load(&eng.g);
        let text = if o.raw { o.prompt.clone() } else { first_turn(o, &o.prompt) };
        let toks = tk.encode(&text, true);
        eng.set_tokens(0, &toks);
        (eng, tk, toks)
    };
    if std::env::var("INK_BISECT").is_ok() {
        // per-visit residual bisection: run with stop=k (k=1..48), read last_out (real, post-wait).
        // Compares the DECODE step at len-1 against the BATCH verify row 0 (same position).
        let (ed, _td0, toks_ref) = mk("a");
        let lenb = toks_ref.len();
        let (ebs, _tb0, _) = mk("a");
        *ebs.vlog.borrow_mut() = Some(ebs.gpu.buffer((8 * VPAD + 8 * DE + 512) * 4));
        use std::io::Write;
        let mut out = std::io::BufWriter::new(std::io::stderr());
        let ks: Vec<usize> = std::env::var("INK_KS").ok().map(|v| v.split(',').filter_map(|s| s.parse().ok()).collect()).unwrap_or_else(|| (1..=48).collect());
        for k in ks {
            // decode side (full prefill, stopped step)
            ed.stop.set(usize::MAX);
            let cb = ed.gpu.cmd();
            ed.encode_prefill(&cb, 0, lenb, false, false);
            cb.commit(); cb.waitUntilCompleted();
            if k == 1 {
                let chi = 2usize * 8 * 128 * 3;
                let rd = |p: *const f32, c: usize| unsafe { std::slice::from_raw_parts(p.add(chi + c * 3), 3) };
                let fmt = |s: &[f32]| s.iter().map(|x| format!("{x:.3}")).collect::<Vec<_>>().join(",");
                eprintln!("[cs-prefill-d] c=0: [{}]", fmt(rd(ed.cs_ptr(), 0)));
            }
            if std::env::var("INK_MIXDBG").is_ok() { ed.mix_dbg.set(ed.ar.kdyn as i32); }
            ed.stop.set(k);
            ed.gen_reserve(lenb - 1);
            ed.step(lenb - 1, true, true).waitUntilCompleted();
            let lo = ed.last_out.get();
            let doff = lo * 2304usize;
            let v = unsafe { std::slice::from_raw_parts(ed.arena_ptr().add(doff), 2304) };
            // batch side (full prefill, stopped verify)
            ebs.stop.set(usize::MAX);
            let cb = ebs.gpu.cmd();
            ebs.encode_prefill(&cb, 0, lenb, false, false);
            cb.commit(); cb.waitUntilCompleted();
            if k == 1 {
                // carried conv states right after the PREFILLS (before any step/verify)
                let chi = 2usize * 8 * 128 * 3;
                let rd = |p: *const f32, c: usize| unsafe { std::slice::from_raw_parts(p.add(chi + c * 3), 3) };
                let fmt = |s: &[f32]| s.iter().map(|x| format!("{x:.3}")).collect::<Vec<_>>().join(",");
                for c in [0usize, 1, 2, 2303] {
                    eprintln!("[cs-carried] c={c}: d=[{}] b=[{}]", fmt(rd(ed.cs_ptr(), c)), fmt(rd(ebs.cs_ptr(), c)));
                }
            }
            let mut b2 = vec![toks_ref[lenb - 1]];
            b2.extend_from_slice(&[777u32; 7]);
            ebs.set_tokens(lenb - 1, &b2);
            ebs.reserve(lenb + 12, true);
            ebs.ensure_batch(8);
            eprintln!("[bisect-dbg] k={k} PRE-verify last_out={} last_mid={} (after prefill)", ebs.last_out.get(), ebs.last_mid.get());
            if std::env::var("INK_MIXDBG").is_ok() { ebs.mix_dbg.set(ebs.batch_kdyn() as i32); }
            ebs.stop.set(k);
            ebs.reset_done();
            let cb = ebs.gpu.cmd();
            ebs.encode_prefill_verify(&cb, lenb - 1, 8);
            cb.commit(); cb.waitUntilCompleted();
            {
                if std::env::var("INK_MIXDBG").is_ok() {
                    let f32v = |da: *const f32, off: usize, n: usize| unsafe { std::slice::from_raw_parts(da.add(off), n) };
                    let show = |tag: &str, v: &[f32]| eprintln!("[{tag}] {}", v.iter().map(|x| format!("{x:.4}")).collect::<Vec<_>>().join(" "));
                    show("mix-d", &f32v(ed.arena_ptr(), ed.ar.kdyn as usize, 18));
                    show("mix-b", &f32v(ebs.arena_ptr(), ebs.batch_kdyn() as usize, 18));
                }
                // final hidden from the PARTIAL chain: decode ar.fout vs verify vlog row 0 (8*vp..8*vp+E floats)
                let da = ed.arena_ptr();
                let fout = unsafe { std::slice::from_raw_parts(da.add(ed.ar.fout as usize), 2304) };
                let vvh = ebs.vlog.borrow().clone();
                if let Some(vlog) = vvh {
                    let vp = VPAD;
                    let vh = unsafe { std::slice::from_raw_parts((vlog.contents().as_ptr() as *const f32).add(8 * vp), 2304) };
                    let mut ss = 0.0f32; let mut mx = 0.0f32;
                    for i in 0..2304 { let d = fout[i] - vh[i]; ss += d * d; if d.abs() > mx { mx = d.abs(); } }
                    eprintln!("[bisect] k={k:2} FINALHIDDEN rmse={:.5} max={:.5} d0={:.3} b0={:.3}", (ss/2304.0f32).sqrt(), mx, fout[0], vh[0]);
                }
            }
            if k == 1 {
                // LAYER-0 INPUT at real precision: decode ar.inp (f32) vs batch b.xh (fp16)
                {
                    let da = ed.arena_ptr();
                    let ba = ebs.arena_ptr();
                    let di = unsafe { std::slice::from_raw_parts(da.add(ed.ar.inp[0] as usize), 64) };
                    let bi = unsafe { std::slice::from_raw_parts((ba as *const u16).add(ebs.batch_xh0() as usize * 2), 64) };
                    let h2f = |h: u16| f32::from_bits(((h as u32) << 16) as u32);
                    let mut ss = 0.0f32; let mut mx = 0.0f32;
                    for i in 0..64 { let d = di[i] - h2f(bi[i]); ss += d*d; if d.abs() > mx { mx = d.abs(); } }
                    eprintln!("[xin] decode inp0 (f32) vs batch xh0 (fp16): rmse={:.6} max={:.6} d0..3={:.4} {:.4} {:.4} {:.4} b0..3={:.4} {:.4} {:.4} {:.4}", (ss/64.0f32).sqrt(), mx, di[0],di[1],di[2],di[3], h2f(bi[0]),h2f(bi[1]),h2f(bi[2]),h2f(bi[3]));
                }
                // EMBEDDING + TOKEN at row 0: decode vec0 vs batch vec0
                {
                    let da = ed.arena_ptr();
                    let ba = ebs.arena_ptr();
                    let de = unsafe { std::slice::from_raw_parts(da.add(0), 32) };
                    let be = unsafe { std::slice::from_raw_parts(ba.add(ebs.batch_vec0() as usize), 32) };
                    let mut ss = 0.0f32; let mut mx = 0.0f32;
                    for i in 0..32 { let dd = de[i] - be[i]; ss += dd*dd; if dd.abs() > mx { mx = dd.abs(); } }
                    eprintln!("[emb0] rmse={:.5} max={:.5} d0..3={:.3} {:.3} {:.3} {:.3} b0..3={:.3} {:.3} {:.3} {:.3}", (ss/32.0f32).sqrt(), mx, de[0],de[1],de[2],de[3], be[0],be[1],be[2],be[3]);
                    eprintln!("[tok] decode tok@25={} batch tok@25={}", ed.token_at(25), ebs.token_at(25));
                }
                // LAYER-0 MIXED INPUT + Q PROJECTION: decode ar.inp[0]/ar.q vs batch b.inp[0]/b.q, row 0
                {
                    let da = ed.arena_ptr();
                    let ba = ebs.arena_ptr();
                    let cmp = |tag: &str, d: &[f32], b: &[f32]| {
                        let mut ss = 0.0f32; let mut mx = 0.0f32;
                        let n = d.len().min(b.len());
                        for i in 0..n { let dd = d[i] - b[i]; ss += dd*dd; if dd.abs() > mx { mx = dd.abs(); } }
                        eprintln!("[{tag}] rmse={:.5} max={:.5} d0..3={:.3} {:.3} {:.3} {:.3} b0..3={:.3} {:.3} {:.3} {:.3}", (ss / n as f32).sqrt(), mx, d[0],d[1],d[2],d[3], b[0],b[1],b[2],b[3]);
                    };
                    let di = unsafe { std::slice::from_raw_parts(da.add(ed.ar.inp[0] as usize), 64) };
                    let bi = unsafe { std::slice::from_raw_parts(ba.add(ebs.batch_inp0() as usize), 64) };
                    cmp("inp0", di, bi);
                    let dq = unsafe { std::slice::from_raw_parts(da.add(ed.ar.q as usize), 64) };
                    let bq = unsafe { std::slice::from_raw_parts(ba.add(ebs.batch_q() as usize), 64) };
                    cmp("q0", dq, bq);
                }
                // LAYER-0 RESIDUAL (postconv out) direct: decode Arena::vec(last_out) vs batch vec(2) row0
                {
                    let doff = ed.last_out.get() * 2304;
                    let dv = unsafe { std::slice::from_raw_parts(ed.arena_ptr().add(doff), 2304) };
                    let boff = ebs.batch_vec0() as usize + 2 * ebs.batch_cap() * 2304usize;
                    let bv = unsafe { std::slice::from_raw_parts(ebs.arena_ptr().add(boff), 2304) };
                    let mut ss = 0.0f32; let mut mx = 0.0f32;
                    for i in 0..2304 { let d = dv[i] - bv[i]; ss += d * d; if d.abs() > mx { mx = d.abs(); } }
                    eprintln!("[res0] layer0 residual rmse={:.5} max={:.5} d0..3={:.3} {:.3} {:.3} {:.3} b0..3={:.3} {:.3} {:.3} {:.3}", (ss/2304.0f32).sqrt(), mx, dv[0],dv[1],dv[2],dv[3], bv[0],bv[1],bv[2],bv[3]);
                }
                // CARRIED POSTCONV STATE (slot 0, channels 0..3): decode vs batch
                {
                    let chi = 2usize * 8 * 128 * 3;          // 2*NKV*HD*3
                    let rd = |p: *const f32, c: usize| unsafe { std::slice::from_raw_parts(p.add(chi + c * 3), 3) };
                    let d = ed.cs_ptr();
                    let b = ebs.cs_ptr();
                    let fmt = |s: &[f32]| s.iter().map(|x| format!("{x:.3}")).collect::<Vec<_>>().join(",");
                    for c in [0usize, 1, 2, 64, 2303] {
                        eprintln!("[cs] c={c}: d=[{}] b=[{}]", fmt(rd(d, c)), fmt(rd(b, c)));
                    }
                }
                // LAYER-0 ATTENTION OUTPUT: decode ar.attn_g (f32) vs batch b.agh (fp16), row 0
                {
                    let da = ed.arena_ptr();
                    let d_attn = unsafe { std::slice::from_raw_parts(da.add(ed.ar.attn_g as usize), 2304) };
                    let bh = unsafe { std::slice::from_raw_parts((ebs.arena_ptr() as *const u16).add(ebs.batch_agh() as usize), 2304) };
                    let h2f = |h: u16| f32::from_bits(((h as u32) << 16) as u32);
                    let mut ss = 0.0f32;
                    let mut mx = 0.0f32;
                    for i in 0..2304 { let d = d_attn[i] - h2f(bh[i]); ss += d * d; if d.abs() > mx { mx = d.abs(); } }
                    eprintln!("[attn-out] layer0 row0 rmse={:.5} max={:.5} d0={:.3} b0={:.3}", (ss / 2304.0f32).sqrt(), mx, d_attn[0], h2f(bh[0]));
                }
                // sink values: b.sink region (t*NH floats), row 0 heads 0..8
                {
                    let a = ebs.arena_ptr();
                    let so = (ebs.batch_sink() as usize);
                    let s = unsafe { std::slice::from_raw_parts(a.add(so), 16) };
                    eprintln!("[sink] row0 heads0..15: {:?}", &s[..8]);
                }
                // full scratch scan: find the first 16-run of nonzero halves
                {
                    let vs = ebs.arena_ptr() as *const u16;
                    let base = ebs.batch_sk() as usize * 2;
                    let mut found = 0usize;
                    for i in (0..200000usize).step_by(16) {
                        let r = unsafe { std::slice::from_raw_parts(vs.add(base + i), 16) };
                        if r.iter().any(|&x| x != 0) { found = i; break; }
                    }
                    if found > 0 {
                        let r = unsafe { std::slice::from_raw_parts(vs.add(base + found), 16) };
                        eprintln!("[scratch-first] idx={found}: {r:?}");
                    } else {
                        eprintln!("[scratch-first] NO nonzero halves in 200k");
                    }
                }
                // scratch history check: read fp16 halves at the kcopy history region
                let vs = ebs.arena_ptr() as *const u16;
                let h16 = |idx: usize| unsafe { std::slice::from_raw_parts(vs.add(ebs.batch_sk() as usize * 2 + idx * 128), 8) };
                let hidx = |pos: usize| pos + 1024 + 64 - (lenb - 1);  // idx = pos - kpos0 (g=0)
                eprintln!("[scratch] hist pos={} idx={}: {:?}", lenb - 2, hidx(lenb - 2), h16(hidx(lenb - 2)));
                eprintln!("[scratch] hist pos={} idx={}: {:?}", lenb - 3, hidx(lenb - 3), h16(hidx(lenb - 3)));
                eprintln!("[scratch] batch row0 idx={}:  {:?}", hidx(lenb - 1), h16(hidx(lenb - 1)));
                // the RING itself: kv_swa at pos*128 halves for positions 0..2, 25
                let rp = ebs.kv_swa_ptr() as *const u16;
                for pos in [0usize, 1, 2, 25] {
                    let r = unsafe { std::slice::from_raw_parts(rp.add(pos * 128), 8) };
                    eprintln!("[ring] swa pos={pos}: {r:?}");
                }
            }
            // k==2: LAYER-1 locus. Compare the decode's prepared query (ar.q f32) vs the batch's
            // (b.qp fp16, row 0) for the target position, and the layer-1 input conv residual.
            if k <= 2 {
                for i in 0..4 { eprintln!("[swa] layer {i}: swa={} norm={} (EXT swa rows)", ebs.layers[i].swa, if ebs.layers[i].attn_norm >= 0 {"Y"} else {"n"}); }
                let da = ed.arena_ptr();
                let ba = ebs.arena_ptr();
                let h2f = |h: u16| f32::from_bits(((h as u32) << 16) as u32);
                {
                    let dq = unsafe { std::slice::from_raw_parts(da.add(ed.ar.q as usize), 128) };
                    let bq = unsafe { std::slice::from_raw_parts((ba as *const u16).add(ebs.batch_q() as usize), 128) };
                    let mut ss = 0.0f32; let mut mx = 0.0f32;
                    for i in 0..128 { let d = dq[i] - h2f(bq[i]); ss += d * d; if d.abs() > mx { mx = d.abs(); } }
                    eprintln!("[k2-q] query rmse={:.5} max={:.5} d0={:.4} b0={:.4}", (ss/128.0f32).sqrt(), mx, dq[0], h2f(bq[0]));
                }
                // layer-1 MIXED INPUT xin (feeds QKV): decode ar.inp[0] f32 vs batch xh0 fp16 row0
                {
                    let da = ed.arena_ptr();
                    let ba = ebs.arena_ptr();
                    let h2f = |h: u16| f32::from_bits(((h as u32) << 16) as u32);
                    let di = unsafe { std::slice::from_raw_parts(da.add(ed.ar.inp[0] as usize), 64) };
                    let v0 = ebs.batch_inp0() as usize;
                    eprintln!("[k2-xin] decode ar.inp[0]= {:.4} {:.4} {:.4} {:.4}", di[0],di[1],di[2],di[3]);
                    for r in 0..8usize {
                        let brd = unsafe { std::slice::from_raw_parts(ba.add(v0 + r * engine::E), 4) };
                        eprintln!("[k2-xin] batch inp0 row{r}: {:.4} {:.4} {:.4} {:.4}", brd[0],brd[1],brd[2],brd[3]);
                    }
                    eprintln!("[k2-ctx] batch vec0={} cap={} ; expected b.vec(2)=vec0+{} = {} ; decode last_out={}", ebs.batch_vec0(), ebs.batch_cap(), 2*ebs.batch_cap()*2304usize, ebs.batch_vec0() + (2*ebs.batch_cap()*2304) as u32, ed.last_out.get());
                    let b2 = unsafe { std::slice::from_raw_parts(ba.add((ebs.batch_vec0() + (2*ebs.batch_cap()*2304) as u32) as usize), 4) };
                    let b1 = unsafe { std::slice::from_raw_parts(ba.add((ebs.batch_vec0() + (ebs.batch_cap()*2304) as u32) as usize), 4) };
                    eprintln!("[k2-vec] k={k} batch b.vec(1)row0={:.4} {:.4} {:.4} {:.4} ; b.vec(2)row0={:.4} {:.4} {:.4} {:.4}", b1[0],b1[1],b1[2],b1[3], b2[0],b2[1],b2[2],b2[3]);
                    eprintln!("[k2-addr] b.inp0={} b.vec(2)={} b.xh0={} b.q={} b.wofout={}", ebs.batch_inp0(), ebs.batch_vec0()+(2*ebs.batch_cap()*2304) as u32, ebs.batch_xh0(), ebs.batch_q(), ebs.batch_wo_y());
                    if k == 2 {
                        for vid in [0usize,2,3,4,5,6] {
                            let v = unsafe { std::slice::from_raw_parts(ba.add((ebs.batch_vec0() + (vid*ebs.batch_cap()*2304) as u32) as usize), 4) };
                            eprintln!("[k2-all] vec[{vid}] row0={:.4} {:.4} {:.4} {:.4} @{}", v[0],v[1],v[2],v[3], ebs.batch_vec0()+(vid*ebs.batch_cap()*2304) as u32);
                        }
                        if let Some(vlog) = ebs.vlog.borrow().clone() {
                            let v = unsafe { std::slice::from_raw_parts(vlog.contents().as_ptr() as *const f32, 4) };
                            eprintln!("[k2-dbg2] vec0={:.4} {:.4} {:.4} {:.4}", v[0],v[1],v[2],v[3]);
                            let v2 = unsafe { std::slice::from_raw_parts((vlog.contents().as_ptr() as *const f32).add(engine::E), 4) };
                            eprintln!("[k2-dbg2] ffnout={:.4} {:.4} {:.4} {:.4}", v2[0],v2[1],v2[2],v2[3]);
                        }
                    }
                }
            }
            let _ = out.flush();
        }
        std::process::exit(0);
    }
    let (ea, _tka, toks_ref) = mk("a");
    let len = toks_ref.len();
    let z0 = std::env::var("INK_P0ZERO").is_ok();
    let toks: Vec<u32> = if z0 { toks_ref[..8].to_vec() } else { toks_ref.clone() };
    let len = if z0 { 0usize } else { len };
    let base: i64 = if z0 { 0 } else { len as i64 - 1 };
    let P = |i: usize| (base + i as i64) as usize;
    // sequential baseline: g_i = token at position base+i+1 (greedy continuation)
    if !z0 {
        let cb = ea.gpu.cmd();
        ea.encode_prefill(&cb, 0, len, false, false);
        cb.commit(); cb.waitUntilCompleted();
    }
    let mut g = vec![0u32; 9];
    let mut seq_hidden: Vec<Vec<f32>> = Vec::new();
    let mut seq_logits: Vec<(f32, f32, f32)> = Vec::new();   // (top1, top2, span) per decoded position
    for i in 0..9 {
        ea.gen_reserve(P(i));
        ea.step(P(i), true, true).waitUntilCompleted();
        g[i] = ea.token_at(P(i) + 1);
        // capture the sequential's final hidden (the depth-mixed, output-norm'd row pre-lmhead)
        let fout = unsafe { std::slice::from_raw_parts(ea.arena_ptr().add(ea.ar.fout as usize), 2304) };
        seq_hidden.push(fout.to_vec());
        // top-3 logits at the position the step just predicted (ar.logits), RAW
        let lg = unsafe { std::slice::from_raw_parts(ea.arena_ptr().add(ea.ar.logits as usize), VPAD) };
        let mut top: Vec<(f32, usize)> = lg.iter().take(VPAD).enumerate().map(|(j, &x)| (x, j)).collect();
        top.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
        seq_logits.push((top[0].0, top[1].0, top[0].0 - top[1].0));
    }
    // batched verify on a same-state engine: batch [last, g0..g7] at positions len-1..len+7
    let (eb, _tkb, _) = mk("b");
    *eb.vlog.borrow_mut() = Some(eb.gpu.buffer((8 * VPAD + 8 * DE + 512) * 4));
    let mut batch = vec![if z0 { toks_ref[0] } else { toks[len - 1] }];
    let bpos = P(0);
    if std::env::var("INK_LEAKTEST").is_ok() {
        // rows 0-3 inputs = true continuation; rows 4-7 = garbage. If rows 0-3 predictions change
        // vs the true-run, future rows leak backward into earlier rows (anti-causal state chain).
        batch.extend_from_slice(&[g[0], g[1], g[2], 777, 888, 999, 1111]);
    } else {
        batch.extend_from_slice(&g[..7]);
    }
    let noanchor = std::env::var("INK_NOANCHOR").is_ok();
    eb.set_tokens(bpos + if noanchor { 1 } else { 0 }, &batch[if noanchor { 1 } else { 0 }..]);
    eb.reserve((bpos + 12).max(64), true);
    eb.ensure_batch(8);
    let cb = eb.gpu.cmd();
    eb.encode_prefill_verify(&cb, bpos + if noanchor { 1 } else { 0 }, if noanchor { 7 } else { 8 });
    cb.commit(); cb.waitUntilCompleted();
    // single-row verify comparison: 8 separate t=1 verify calls (each row is the LAST -> exact path)
    let (ec, _tkc, _) = mk("c");
    *ec.vlog.borrow_mut() = Some(ec.gpu.buffer((8 * VPAD + 8 * DE + 512) * 4));
    let mut one = vec![0u32; 8];
    for i in 0..8 {
        let pp = P(i);
        ec.set_tokens(pp, &[batch[i]]);
        ec.gen_reserve(pp);
        ec.ensure_batch(4);
        let cb = ec.gpu.cmd();
        ec.encode_prefill_verify(&cb, pp, 1);
        cb.commit(); cb.waitUntilCompleted();
        one[i] = ec.token_at(pp + 1);
    }
    let seq = format!("seq : {}", g.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(", "));
    let ver = format!("vrfy: {}", (0..8).map(|i| eb.token_at(len + i).to_string()).collect::<Vec<_>>().join(", "));
    let one_s = format!("one : {}", one.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(", "));
    println!("{seq}");
    println!("{ver}");
    println!("{one_s}");
    for i in 0..8 { if one[i] != g[i] { println!("  SINGLE-ROW {i}: seq {} vs one {}", g[i], one[i]); } }
    for i in 0..8 {
        let m = if eb.token_at(len + i) == g[i] { "  ok" } else { "DIFF" };
        if m == "DIFF" { println!("  row {i} (pos {}) seq {} vs verify {}", len + i, g[i], eb.token_at(len + i)); }
    }
    // read back the vlog rows: t logits rows ([i*vp]) then t hidden rows ([t*vp + i*E])
    let vb = eb.vlog.borrow().clone();
    if let Some(vlog) = vb {
        let vp = VPAD;
        let e = 2304usize;
        let c = vlog.contents().as_ptr() as *const f32;
        let v = |base: usize, n: usize| unsafe { std::slice::from_raw_parts(c.add(base), n) };
        let fmt = |s: &[f32]| s.iter().map(|x| format!("{x:.2}")).collect::<Vec<_>>().join(",");
        println!("logits row0 [0..8]      : {}", fmt(v(0 * vp, 8)));
        println!("logits row1 [0..8]      : {}", fmt(v(1 * vp, 8)));
        println!("logits row2 [0..8]      : {}", fmt(v(2 * vp, 8)));
        println!("hidden row1 [0..8]      : {}", fmt(v(8 * vp + e, 8)));
        println!("hidden row1 sum[..64]   : {:.1}", v(8 * vp + e, 64).iter().sum::<f32>());
        println!("hidden row0 sum[..64]   : {:.1}", v(8 * vp, 64).iter().sum::<f32>());
        // per-row logits: top-2 + span, vs the sequential decode's at the SAME position
        for i in 0..8 {
            let lrow = unsafe { std::slice::from_raw_parts(c.add(i * vp), vp) };
            let mut top: Vec<(f32, usize)> = lrow.iter().enumerate().map(|(j, &x)| (x, j)).collect();
            top.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
            let (t1, t2) = (top[0].0, top[1].0);
            if i < seq_logits.len() {
                let (s1, s2, span) = seq_logits[i];
                println!("row {i}: verify top {:.3}/{:.3} (span {:.3})  | seq top {:.3}/{:.3} (span {:.3})  diff-span {:.3}",
                         t1, t2, t1 - t2, s1, s2, span, (t1 - t2) - span);
            }
        }
        // per-row hidden diff vs the sequential's per-position hidden
        for i in 0..8 {
            let vh: Vec<f32> = unsafe { std::slice::from_raw_parts(c.add(8 * vp + i * e), e) }.to_vec();
            if i < seq_hidden.len() {
                let d: f32 = vh.iter().zip(&seq_hidden[i]).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                let dd = || { let s: f32 = vh.iter().zip(&seq_hidden[i]).map(|(a, b)| (a - b) * (a - b)).sum(); (s / e as f32).sqrt() };
                println!("row {i}: hidden maxdiff {d:.4} rmse {:.4} (pred {})", dd(), eb.token_at(len + i));
            }
        }
    }
}

/// dev: dump a GGUF's kv + tensor metadata through the engine's own parser (python reads it to
/// build the draft trainer / converter). Uses --draft PATH if given, else -m.
fn gvmeta(o: &Opts) {
    use inkling::gguf::Gguf;
    let default_draft = "draft/dspark-Inkling-2-Mini-Q8_0.gguf";
    let path = if o.draft != default_draft { &o.draft } else { &o.model };
    let g = Gguf::open(path).unwrap();
    println!("PATH {path}");
    let mut kvs: Vec<(&String, &inkling::gguf::Value)> = g.kv.iter().collect();
    kvs.sort_by_key(|(k, _)| (**k).clone());
    for (k, v) in kvs { println!("KV {k}={v:?}"); }
    let mut ts: Vec<(&String, &inkling::gguf::Tensor)> = g.tensors.iter().collect();
    ts.sort_by_key(|(k, _)| (**k).clone());
    for (name, t) in ts {
        println!("T {name} ty={} ne={:?} off={} nbytes={}", t.ty, t.ne, t.file_off, t.nbytes);
    }
}

/// dev: capture (token id, 4 DSpark taps) per position for draft retraining.
/// Prefills the prompt in ≤64-token chunks with full tap capture (verify path), then greedily
/// decodes `n` tokens capturing the taps of every position. Records, per position i:
/// u32 id_i (the token at i), then 4*DE f32 taps (slots visits 5/23/41 + the normalised final row).
/// The trainer replays the DSpark draft forward against these (taps -> true next token) pairs.
fn tapsdump(o: &Opts) {
    use inkling::draft::{DE, VPAD};
    use std::io::Write;
    let eng = Engine::load(&o.model, o.ctx);
    let tk = Tokenizer::load(&eng.g);
    let text = if o.raw { o.prompt.clone() } else { first_turn(o, &o.prompt) };
    let toks = tk.encode(&text, true);
    let nrec = o.n.max(8);
    let ndec = nrec + 8;                      // +8 tail so the trainer has supervision for all links
    let total = toks.len() + ndec;
    assert!(total + 8 <= o.ctx, "tapsdump: ctx {} too small for {} tokens; use -c {}", o.ctx, total, total + 8);
    let taps = eng.gpu.buffer(4 * 64 * DE * 4);
    *eng.taps.borrow_mut() = Some(taps.clone());
    eng.taps_rows.set(64);
    eng.set_tokens(0, &toks);
    eng.reserve(total + 8, true);
    eng.ensure_batch(64);
    let mut out = std::io::BufWriter::new(std::fs::File::create(&o.reference).unwrap());
    out.write_all(&0x54534150u32.to_le_bytes()).unwrap();       // "TAPS"
    out.write_all(&(DE as u32).to_le_bytes()).unwrap();
    out.write_all(&((toks.len() + nrec) as u64).to_le_bytes()).unwrap();  // record count; ids 0..n_records+8 (trailer)
    let saved_tail = eng.tail.get();
    eng.tail.set(false);                        // every row must compute exactly for the taps
    let snap_row = |c: *const f32, s: usize, r: usize, out: &mut std::io::BufWriter<std::fs::File>| {
        let row = unsafe { std::slice::from_raw_parts(c.add((s * 64 + r) * DE), DE) };
        for &v in row { out.write_all(&v.to_le_bytes()).unwrap(); }
    };
    // ---- prompt prefill: tap capturing chunks of <=64 (all 4 slots; slot 3 exact with tail=false)
    let mut p0 = 0usize;
    while p0 < toks.len() {
        let t = (toks.len() - p0).min(64);
        let cb = eng.gpu.cmd();
        eng.encode_prefill(&cb, p0, t, false, false);
        cb.commit(); cb.waitUntilCompleted();
        let c = taps.contents().as_ptr() as *const f32;
        for r in 0..t {
            out.write_all(&toks[p0 + r].to_le_bytes()).unwrap();
            for s in 0..4 { snap_row(c, s, r, &mut out); }
        }
        p0 += t;
    }
    // ---- greedy decode with tap capture, recording positions len..len+nrec
    let mut pos = toks.len();
    while pos < total {
        eng.gen_reserve(pos);
        eng.step(pos, true, true).waitUntilCompleted();
        if pos < toks.len() + nrec {
            let c = taps.contents().as_ptr() as *const f32;
            out.write_all(&eng.token_at(pos).to_le_bytes()).unwrap();
            for s in 0..4 { snap_row(c, s, 0, &mut out); }
        }
        pos += 1;
        if pos % 2000 == 0 { eprintln!("tapsdump: {pos}/{total} positions"); }
    }
    eng.tail.set(saved_tail);
    // trailer: the extra decoded ids (positions len+nrec .. total-1) the trainer needs for the last
    // links' supervision. The trainer reconstructs ids[0..total] = recorded ids + this trailer.
    for p in (toks.len() + nrec)..total { out.write_all(&eng.token_at(p).to_le_bytes()).unwrap(); }
    out.flush().unwrap();
    eprintln!("tapsdump: wrote {} records (+{} tail ids) to {}", nrec + toks.len(), ndec - nrec, o.reference);
}

/// dev: cost of a batched pass of T tokens vs one decode step
fn vcost(o: &Opts) {
    let eng = Engine::load(&o.model, o.ctx);
    eng.reserve(o.ctx, false); eng.ensure_batch(eng.chunk);      // dev tool: everything pre-allocated
    eng.reset();
    eng.set_tokens(0, &(0..4096).map(|i| 1000 + (i * 7) % 5000).collect::<Vec<u32>>());
    let pos = 300usize;
    let time = |f: &dyn Fn(&metal::CmdBuf)| -> f64 {
        let mut ts = Vec::new();
        for _ in 0..12 { let cb = eng.gpu.cmd(); f(&cb); cb.commit(); cb.waitUntilCompleted(); ts.push(cb.GPUEndTime() - cb.GPUStartTime()); }
        ts.sort_by(|a, b| a.partial_cmp(b).unwrap()); ts[6] * 1e3
    };
    let step = time(&|cb| eng.encode_step(cb, pos, true, true));
    println!("decode step: {step:.2} ms");
    for t in [1usize, 2, 4, 8, 16] {
        let pf = time(&|cb| eng.encode_prefill(cb, pos, t, true, true));
        println!("batched pass T={t:2}: {pf:6.2} ms = {:4.2} steps", pf / step);
    }
}

/// Clean full-chain comparison: decode a single token at position L-1 vs the batched verify row 0 at the same
/// position, each on its OWN fresh engine (no stop tricks, no shared state). Compares the normed final hidden
/// (decode ar.fout vs verify vlog row 0) and the emitted argmax.
fn vrow(o: &Opts) {
    use inkling::draft::{DE, VPAD};
    const E: usize = 2304;
    let load = || {
        let eng = Engine::load(&o.model, o.ctx);
        eng.reserve(o.ctx, false);
        eng.ensure_batch(eng.chunk);
        let tk = Tokenizer::load(&eng.g);
        let text = if o.raw { o.prompt.clone() } else { first_turn(o, &o.prompt) };
        let toks = tk.encode(&text, true);
        (eng, tk, toks)
    };
    let prefill_prefix = |eng: &Engine, toks: &[u32]| {
        eng.set_tokens(0, toks);
        let mut p0 = 0usize;
        while p0 < toks.len() {
            let csz = std::env::var("INK_PCHUNK").ok().and_then(|v| v.parse().ok()).unwrap_or(eng.chunk);
            let t = (toks.len() - p0).min(csz);
            let cb = eng.gpu.cmd();
            eng.encode_prefill(&cb, p0, t, false, false);
            cb.commit(); cb.waitUntilCompleted();
            p0 += t;
        }
    };
    let (ed, _t1, toks) = load();
    let lenb = toks.len();
    assert!(lenb >= 2, "need at least 2 tokens");
    let pos = lenb - 1;
    // ---- decode side
    let sim = std::env::var("INK_SPECSIM").is_ok();
    let envon = |k: &str| sim || std::env::var(k).is_ok();
    if envon("INK_PREPARE") { ed.prepare(lenb, lenb); }
    if envon("INK_TAPS") { *ed.taps.borrow_mut() = Some(ed.gpu.buffer(4 * 64 * DE * 4)); ed.taps_rows.set(64); }
    let tailoff = envon("INK_TAILOFF");
    if tailoff { ed.tail.set(false); }
    let prefall = envon("INK_PREFALL");
    if prefall { prefill_prefix(&ed, &toks[..=pos]); } else { prefill_prefix(&ed, &toks[..pos]); }
    if tailoff { ed.tail.set(true); }
    ed.set_tokens(pos, &[toks[pos]]);
    ed.gen_reserve(pos);
    ed.step(pos, true, true).waitUntilCompleted();
    let d_am = ed.token_at(pos + 1);
    let dh = unsafe { std::slice::from_raw_parts(ed.arena_ptr().add(ed.ar.fout as usize), E) }.to_vec();
    // ---- verify side (fresh engine)
    let (eb, _t2, _) = load();
    *eb.vlog.borrow_mut() = Some(eb.gpu.buffer((8 * VPAD + 8 * DE + 512) * 4));
    prefill_prefix(&eb, &toks[..pos]);
    let mut b = vec![toks[pos]];
    b.extend_from_slice(&[777u32; 7]);
    eb.set_tokens(pos, &b);
    eb.reserve(pos + 9, true);
    eb.ensure_batch(8);
    let cb = eb.gpu.cmd();
    eb.encode_prefill_verify(&cb, pos, 8);
    cb.commit(); cb.waitUntilCompleted();
    let v_am = eb.token_at(pos + 1);
    let vlog = eb.vlog.borrow().clone().unwrap();
    let vp = VPAD;
    let vh = unsafe { std::slice::from_raw_parts((vlog.contents().as_ptr() as *const f32).add(8 * vp), E) };
    let (mut ss, mut mx) = (0.0f32, 0.0f32);
    for i in 0..E { let d = dh[i] - vh[i]; ss += d * d; if d.abs() > mx { mx = d.abs(); } }
    let rmse = (ss / E as f32).sqrt();
    eprintln!("[vrow] L={lenb} pos={pos} hidden rmse={rmse:.6} max={mx:.6} d0..3={:.4} {:.4} {:.4} {:.4} v0..3={:.4} {:.4} {:.4} {:.4}",
              dh[0], dh[1], dh[2], dh[3], vh[0], vh[1], vh[2], vh[3]);
    eprintln!("[vrow] decode argmax={d_am} verify argmax={v_am} {}", if d_am == v_am { "OK" } else { "XX" });
}

/// Per-row batch-vs-decode argmax over D KNOWN prompt tokens: prefill 0..pos-1, then (a) D sequential decode
/// steps, (b) one verify batch of the same D tokens. Row i's argmax must match. Isolates later-row batch bugs.
fn vrows(o: &Opts) {
    use inkling::draft::{DE, VPAD};
    const E: usize = 2304;
    let D: usize = std::env::var("INK_D").ok().and_then(|v| v.parse().ok()).unwrap_or(7);
    let load = || {
        let eng = Engine::load(&o.model, o.ctx);
        eng.reserve(o.ctx, false);
        eng.ensure_batch(eng.chunk);
        let tk = Tokenizer::load(&eng.g);
        let text = if o.raw { o.prompt.clone() } else { first_turn(o, &o.prompt) };
        let toks = tk.encode(&text, true);
        (eng, tk, toks)
    };
    let prefill = |eng: &Engine, toks: &[u32]| {
        eng.set_tokens(0, toks);
        let mut p0 = 0usize;
        while p0 < toks.len() { let t = (toks.len() - p0).min(eng.chunk); let cb = eng.gpu.cmd(); eng.encode_prefill(&cb, p0, t, false, false); cb.commit(); cb.waitUntilCompleted(); p0 += t; }
    };
    let (ed, _t, toks) = load();
    let l = toks.len();
    assert!(l > D + 2, "prompt too short for D={D}");
    let pos = std::env::var("INK_POS").ok().and_then(|v| v.parse().ok()).filter(|&p| p + D + 1 <= l).unwrap_or(l - D - 1);
    prefill(&ed, &toks[..pos]);
    let mut dam = Vec::new();
    let mut dh: Vec<Vec<f32>> = Vec::new();
    for i in 0..D {
        ed.set_tokens(pos + i, &[toks[pos + i]]);
        ed.gen_reserve(pos + i);
        ed.step(pos + i, true, true).waitUntilCompleted();
        dam.push(ed.token_at(pos + i + 1));
        dh.push(unsafe { std::slice::from_raw_parts(ed.arena_ptr().add(ed.ar.fout as usize), E) }.to_vec());
    }
    let (eb, _t2, _) = load();
    *eb.vlog.borrow_mut() = Some(eb.gpu.buffer((8 * VPAD + 8 * DE + 512) * 4));
    prefill(&eb, &toks[..pos]);
    eb.set_tokens(pos, &toks[pos..pos + D]);
    eb.reserve(pos + D + 2, true);
    eb.ensure_batch(D);
    let cb = eb.gpu.cmd();
    eb.encode_prefill_verify(&cb, pos, D);
    cb.commit(); cb.waitUntilCompleted();
    let mut ok = 0;
    let vl = eb.vlog.borrow().clone().unwrap();
    let hbase = D * VPAD;
    for i in 0..D {
        let v = eb.token_at(pos + i + 1);
        if v == dam[i] { ok += 1; }
        let vh = unsafe { std::slice::from_raw_parts((vl.contents().as_ptr() as *const f32).add(hbase + i * E), E) };
        let (mut ss, mut mx) = (0.0f32, 0.0f32);
        for j in 0..E { let d = dh[i][j] - vh[j]; ss += d * d; if d.abs() > mx { mx = d.abs(); } }
        // CPU argmax over the dumped row-i logits (vlog at i*VPAD)
        let lgf = unsafe { std::slice::from_raw_parts((vl.contents().as_ptr() as *const f32).add(i * VPAD), eb.n_vocab) };
        let (mut cbest, mut cidx) = (f32::MIN, 0usize);
        for (j, &x) in lgf.iter().enumerate() { if x > cbest { cbest = x; cidx = j; } }
        eprintln!("[vrows] D={D} pos={pos} row {i} (p={}): decode={} gpu={} cpu={} {} hidrmse={:.5} hidmax={:.4}", pos + i, dam[i], v, cidx, if v == dam[i] { "OK" } else { "XX" }, (ss / E as f32).sqrt(), mx);
    }
    eprintln!("[vrows] {ok}/{D} rows match");
}

/// Compare the 4 DSpark tap rows at one position captured by a DECODE step vs a PREFILL chunk. The draft is
/// trained on prefill taps (tapsdump); if the live decode taps differ, the draft's KV cache (and acceptance) is off.
fn vtaps(o: &Opts) {
    const E: usize = 2304;
    let load = || {
        let eng = Engine::load(&o.model, o.ctx);
        eng.reserve(o.ctx, false);
        eng.ensure_batch(eng.chunk);
        let tk = Tokenizer::load(&eng.g);
        let text = if o.raw { o.prompt.clone() } else { first_turn(o, &o.prompt) };
        let toks = tk.encode(&text, true);
        *eng.taps.borrow_mut() = Some(eng.gpu.buffer(4 * 64 * E * 4));
        eng.taps_rows.set(64);
        (eng, tk, toks)
    };
    let pchunk = 64usize;
    let prefill = |eng: &Engine, toks: &[u32]| {
        eng.set_tokens(0, toks);
        let mut p0 = 0;
        while p0 < toks.len() { let t = (toks.len() - p0).min(pchunk); let cb = eng.gpu.cmd(); eng.encode_prefill(&cb, p0, t, false, false); cb.commit(); cb.waitUntilCompleted(); p0 += t; }
    };
    let read_tap = |eng: &Engine, slot: usize, row: usize| -> Vec<f32> {
        let b = eng.taps.borrow().clone().unwrap();
        unsafe { std::slice::from_raw_parts((b.contents().as_ptr() as *const f32).add((slot * 64 + row) * E), E) }.to_vec()
    };
    let pos = std::env::var("INK_POS").ok().and_then(|v| v.parse().ok()).unwrap_or(300);
    let (ed, _t, toks) = load();
    assert!(pos + 1 < toks.len());
    prefill(&ed, &toks[..pos]);
    ed.set_tokens(pos, &[toks[pos]]);
    ed.gen_reserve(pos);
    ed.step(pos, true, true).waitUntilCompleted();
    let dt: Vec<Vec<f32>> = (0..4).map(|s| read_tap(&ed, s, 0)).collect();
    let (eb, _t2, _) = load();
    prefill(&eb, &toks[..=pos]);
    let row = pos - (pos / pchunk) * pchunk;
    for s in 0..4 {
        let pt = read_tap(&eb, s, row);
        let (mut ss, mut mx) = (0.0f32, 0.0f32);
        for i in 0..E { let d = dt[s][i] - pt[i]; ss += d * d; if d.abs() > mx { mx = d.abs(); } }
        eprintln!("[vtaps] pos={pos} slot {s}: rmse={:.6} max={:.5} decode0..2={:.4} {:.4} {:.4} prefill0..2={:.4} {:.4} {:.4}",
                  (ss / E as f32).sqrt(), mx, dt[s][0], dt[s][1], dt[s][2], pt[0], pt[1], pt[2]);
    }
}

/// Correctness of the fused multi-sequence verify: B seqs share a prefix, then (A) sequential paged decode of
/// D known tokens each vs (B) one fused `verify_packed` call. Per-token argmax must match.
fn vverify(o: &Opts) {
    use inkling::batch::{self, BatchEngine};
    let eng = Engine::load(&o.model, o.ctx);
    let max_mem = BatchEngine::safe_mem_limit(&eng, o.max_mem);
    let tk = Tokenizer::load(&eng.g);
    let text = if o.raw { o.prompt.clone() } else { first_turn(o, &o.prompt) };
    let toks = tk.encode(&text, true);
    let d: usize = std::env::var("INK_D").ok().and_then(|v| v.parse().ok()).unwrap_or(7);
    let b: usize = std::env::var("INK_B").ok().and_then(|v| v.parse().ok()).unwrap_or(4);
    let p_len = toks.len();
    assert!(p_len > d + 2, "prompt too short");
    let prefix = toks.clone();
    let p0 = p_len;
    let known: Vec<Vec<u32>> = (0..b).map(|bi| (0..d).map(|j| (((bi * 101 + j * 37 + 11) % 1500) + 2000) as u32).collect()).collect();
    let init_p = (p0 + d).div_ceil(batch::KV_BLK) * b + 16;
    let swa0 = init_p.min(b * batch::SWA_RING_BLKS + 16);
    let am = |v: &[f32]| v.iter().enumerate().fold((0usize, f32::MIN), |acc, (i, &x)| if x > acc.1 { (i, x) } else { acc }).0;
    // A: prefill each seq into its OWN pages, then sequential paged decode of D known tokens
    let mut a: Vec<Vec<u32>> = vec![Vec::new(); b];
    {
        let mut bea = BatchEngine::try_new(&eng, b, o.ctx, swa0, init_p, true, max_mem).unwrap();
        let pfit: Vec<(usize, &[u32], usize)> = (0..b).map(|bi| (bi, prefix.as_slice(), o.ctx)).collect();
        let (mut sa, _, _) = bea.prefill_packed(&pfit, None);
        let tseq = std::time::Instant::now();
        for j in 0..d {
            for (bi, s) in sa.iter_mut().enumerate() { s.next_tok = known[bi][j]; }
            let lgs = bea.step_logits(&mut sa);
            for bi in 0..b { a[bi].push(am(&lgs[bi]) as u32); }
        }
        let seq_ms = tseq.elapsed().as_secs_f64() * 1e3;
        eprintln!("[vverify] sequential: {seq_ms:.2} ms for {b}x{d} tokens");
    }
    // B: same per-seq prefill, then ONE fused verify of the same D known tokens per seq
    let mut beb = BatchEngine::try_new(&eng, b, o.ctx, swa0, init_p, true, max_mem).unwrap();
    let pfit: Vec<(usize, &[u32], usize)> = (0..b).map(|bi| (bi, prefix.as_slice(), o.ctx)).collect();
    let (mut sb, _, _) = beb.prefill_packed(&pfit, None);
    let items: Vec<(usize, usize, &[u32])> = (0..b).map(|bi| (bi, p0, known[bi].as_slice())).collect();
    let tapsbuf = eng.gpu.buffer(4 * 64 * 2304 * 4);
    *eng.taps.borrow_mut() = Some(tapsbuf.clone());
    eng.taps_rows.set(64);
    let tver = std::time::Instant::now();
    let v = beb.verify_packed(&mut sb, &items);
    {
        let tp = tapsbuf.contents().as_ptr() as *const f32;
        for sl in 0..4 {
            let b = unsafe { std::slice::from_raw_parts(tp.add(sl * 64 * 2304), 2304) };
            let (mut mn, mut mx, mut nan) = (f32::MAX, f32::MIN, 0);
            for &x in b { if x.is_nan() { nan += 1; } else { mn = mn.min(x); mx = mx.max(x); } }
            eprintln!("[vtap] slot {sl} row0: nan={nan} min={mn:.3} max={mx:.3} head={:?}", &b[..4]);
        }
    }
    let ver_ms = tver.elapsed().as_secs_f64() * 1e3;
    eprintln!("[vverify] fused verify: {ver_ms:.2} ms for {b}x{d} = {} tokens", b*d);
    let (mut ok, mut tot) = (0, 0);
    for bi in 0..b { for j in 0..d { tot += 1; if a[bi][j] == v[bi][j] { ok += 1; } else { eprintln!("[vverify] seq {bi} j {j}: seq={} verify={} XX", a[bi][j], v[bi][j]); } } }
    eprintln!("[vverify] B={b} D={d} p0={p0}: {ok}/{tot} per-token argmax match");
    println!("[vverify] {ok}/{tot}");
}

fn main() {
    let (cmd, o) = parse();
    match cmd.as_str() {
        "check" => check(&o),
        "vrow" => vrow(&o),
        "vverify" => vverify(&o),
        "vrows" => vrows(&o),
        "vtaps" => vtaps(&o),
        "debug" => debug(&o),
        "prof" => prof(&o),
        "routes" => routes(&o),
        "tapsdump" => tapsdump(&o),
        // render an OpenAI-style request JSON ({"messages":[...],"tools":[...],"reasoning_effort":...}) to the
        // model's exact chat-template prompt text, using the SAME renderer as `serve` — for faithful corpora.
        "render" => {
            let req: serde_json::Value = serde_json::from_str(&o.prompt).expect("render: --file/-f must be a JSON request");
            let de = if o.default_effort.is_empty() { None } else { Some(o.default_effort.as_str()) };
            match inkling::server::render(&req, de) { Ok(s) => print!("{s}"), Err(e) => { eprintln!("render: {e}"); std::process::exit(1); } }
        }
        "gvmeta" => gvmeta(&o),
        "vdiag" => vdiag(&o),
        "vcost" => vcost(&o),
        "prof_pf" => prof_pf(&o),
        "kmoe" => {
            let eng = Engine::load(&o.model, 4096);

            println!("k_moe_gu   (prod): {:6.1} GB/s", eng.kbench_moe("k_moe_gu", (engine::FF / 4, 8), 128));
            println!("k_moe_down (prod): {:6.1} GB/s", eng.kbench_moe("k_moe_down", (engine::E / 4, 1), 64));
        }
        "kgemm" => {
            let eng = Engine::load(&o.model, 4096);
            let t: usize = std::env::var("INK_T").ok().and_then(|v| v.parse().ok()).unwrap_or(512);
            for (n, bm, bn) in [("kgs_64_128_8", 64, 128), ("kgs_64_64_4", 64, 64), ("kgs_64_32_4", 64, 32), ("kgs_64_96_6", 64, 96), ("kgs_64_112_7", 64, 112), ("kgs_64_192_12", 64, 192), ("kgs_64_256_16", 64, 256), ("kgb_64_128_8", 64, 128), ("kgb_64_64_4", 64, 64), ("kg_iso0_3", 64, 64), ("kg_iso2_3", 64, 64)] {
                println!("{n:>16}: {:5.1} TFLOPs", eng.kbench_gemm(n, bm, bn, t));
            }
        }
        "kmoepf" => {
            // MoE GEMM kernels alone, on the real routing of the prompt's last layer
            let eng = Engine::load(&o.model, o.ctx);
            eng.reserve(o.ctx, false); eng.ensure_batch(eng.chunk);      // dev tool: everything pre-allocated
            eng.tail.set(false);
            let tk = Tokenizer::load(&eng.g);
            let pt = tk.encode(&first_turn(&o, &o.prompt), true);
            let t = pt.len().min(eng.chunk);
            eng.reset();
            eng.set_tokens(0, &pt);
            let cb = eng.gpu.cmd(); eng.encode_prefill(&cb, 0, t, false, false); cb.commit(); cb.waitUntilCompleted();
            let tl = eng.moe_tiles();
            let (gu, dn) = eng.kbench_moe_pf(t);
            println!("T={t}: tiles {} x8sg {} x4sg | gate/up {gu:.1} TFLOPs, down {dn:.1} TFLOPs (real flops)", tl[0].len(), tl[1].len());
        }
        "ksg" => {
            // per-simdgroup tile ops: cost of a tile vs threadgroup size and number of simdgroups that have tokens
            let eng = Engine::load(&o.model, 4096);
            for (name, nsg, nact) in [("kgsg_8", 8, 8), ("kgsgf0_8", 8, 8), ("kgsgf0_8", 8, 6), ("kgsgf0_8", 8, 4), ("kgsgf0_8", 8, 2), ("kgsg_4", 4, 4),
                                      ("kgsgf0_4", 4, 4), ("kgsgf0_4", 4, 2), ("kgsgf0_4", 4, 1), ("kgsg_16", 16, 16), ("kgsgf0_16", 16, 16)] {
                let tf = eng.kbench_sgn(name, nsg, nact, 3840);
                println!("{name:>10} {nsg:2} simdgroups, {nact:2} with tokens: {tf:5.1} TFLOPs -> tile cost {:.2}", (16 * nact) as f64 / tf);
            }
        }
        "qclip" => {
            // dev: are any key dimensions unused by all three query heads of their group?
            let eng = Engine::load(&o.model, 64);
            let pb = unsafe { std::slice::from_raw_parts(eng.pb.contents().as_ptr() as *const f32, eng.pb.length() / 4) };
            for (i, l) in eng.layers.iter().enumerate() {
                let w = &pb[l.q_clip as usize / 4..l.q_clip as usize / 4 + 24 * 128];
                let mut eff: Vec<f32> = (0..8 * 128).map(|c| { let (g, d) = (c / 128, c % 128); (0..3).map(|h| w[(g * 3 + h) * 128 + d].abs()).fold(0f32, f32::max) }).collect();
                eff.sort_by(|a, b| a.partial_cmp(b).unwrap());
                let zeros = eff.iter().filter(|&&x| x == 0.0).count();
                println!("layer {i:2} swa {}: max|qclip| over the 3 heads, per key dim: min {:.4} p5 {:.4} p25 {:.4} median {:.4} max {:.4}  exact zeros {zeros}",
                    l.swa as u8, eff[0], eff[51], eff[256], eff[512], eff[1023]);
            }
        }
        "lazytest" => {
            // dev: does a no-copy Metal buffer over anonymous memory commit pages only when they are touched, and what does
            // the GPU's first touch of a page cost?
            let src = "#include <metal_stdlib>\nusing namespace metal;\nkernel void k_w(device uint * B [[buffer(0)]], constant uint2 & a [[buffer(1)]], uint gid [[thread_position_in_grid]]) { B[a.x + gid * a.y] += gid + 1; }\n";
            let gpu = metal::Gpu::new(src, &["k_w"]);
            let foot = || unsafe { let mut ri: libc::rusage_info_v4 = std::mem::zeroed(); libc::proc_pid_rusage(libc::getpid(), libc::RUSAGE_INFO_V4, &mut ri as *mut _ as *mut libc::rusage_info_t); ri.ri_phys_footprint as f64 / 1048576.0 };
            let len = 1usize << 30;
            let f0 = foot();
            let ptr = unsafe { libc::mmap(std::ptr::null_mut(), len, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_ANON | libc::MAP_PRIVATE, -1, 0) } as *mut u8;
            let buf = gpu.buffer_nocopy(ptr, len);
            println!("footprint: start {f0:.1} MiB, after wrapping 1 GiB of untouched memory {:.1} MiB", foot());
            let run = |first: u32, stride: u32, n: usize| {
                let cb = gpu.cmd(); let e = metal::Enc::new(&cb);
                e.pso(&gpu.pso("k_w")); e.buf(&buf, 0, 0); e.bytes(&[first, stride], 1);
                e.dispatch((n.div_ceil(64), 1, 1), 64); e.end();
                let t = std::time::Instant::now(); cb.commit(); cb.waitUntilCompleted(); t.elapsed().as_secs_f64() * 1e3
            };
            let mib = |m: usize| (m << 18) as u32;      // MiB -> uint index
            let rd = |m: usize| unsafe { *(ptr.add(m << 20) as *const u32) };
            let mut last = foot();
            // pages of the mapping that physically exist (the footprint ledger does not see pages only the GPU has touched)
            let resident = || { let mut v = vec![0i8; len / 16384]; unsafe { libc::mincore(ptr as *mut libc::c_void, len, v.as_mut_ptr()); } v.iter().filter(|&&x| x & 1 != 0).count() as f64 * 16384.0 / 1048576.0 };
            let mut lastr = resident();
            let mut step = |what: &str, ms: f64| { let (f, r) = (foot(), resident()); println!("{what}: {ms:.2} ms, footprint {:+.2} MiB (now {f:.1}), resident in the mapping {:+.2} MiB (now {r:.1})", f - last, r - lastr); last = f; lastr = r; };
            step("GPU writes one word at 0", run(0, 1, 1));
            step("GPU writes one word at 0 again", run(0, 1, 1));
            step("GPU writes one word at 1 MiB", run(mib(1), 1, 1));
            step("GPU writes one word at 100 MiB", run(mib(100), 1, 1));
            step("GPU writes one word at 101 MiB", run(mib(101), 1, 1));
            step("GPU writes one word at 132 MiB", run(mib(132), 1, 1));
            step("GPU writes one word at 164 MiB", run(mib(164), 1, 1));
            step("GPU writes 4 MiB dense at 200 MiB", run(mib(200), 1, 1 << 20));
            step("GPU writes 4 MiB dense at 200 MiB again", run(mib(200), 1, 1 << 20));
            step("GPU writes 32 MiB dense at 300 MiB", run(mib(300), 1, 8 << 20));
            step("GPU writes 32 MiB dense at 300 MiB again", run(mib(300), 1, 8 << 20));
            for i in 0..2048usize { unsafe { *ptr.add((400 << 20) + i * 16384) = 1; } }
            step("CPU touches 32 MiB at 400 MiB", 0.0);
            step("GPU writes 32 MiB dense at 400 MiB (CPU-touched)", run(mib(400), 1, 8 << 20));
            step("GPU writes 32 MiB dense at 400 MiB again", run(mib(400), 1, 8 << 20));
            println!("readback: {} {} {} {} (expect 2 1 1 2)", rd(0), rd(1), rd(100), rd(200));
            // one fresh page per dispatch
            let mut tf = 0.0; let mut tw = 0.0;
            for i in 0..200u32 { tf += run(mib(600) + i * 4096, 1, 64); }
            for i in 0..200u32 { tw += run(mib(600) + i * 4096, 1, 64); }
            step("200 dispatches, one fresh page each", tf);
            println!("per dispatch: fresh page {:.1} us, touched page {:.1} us", tf * 5.0, tw * 5.0);
        }
        "kvprune" => {
            // dev: what does evicting far keys of the full-attention layers cost? Prefill the prompt, decode -n tokens with the
            // whole cache (the reference), then decode the same tokens again with only a share of the far keys kept.
            let eng = Engine::load(&o.model, o.ctx);
            eng.tail.set(false);
            let tk = Tokenizer::load(&eng.g);
            let pt = tk.encode(&first_turn(&o, &o.prompt), true);
            let (n, d) = (pt.len(), if o.n_set { o.n } else { 48 });
            eng.reset(); eng.reserve(n + d + 1, false); eng.ensure_batch(n.min(eng.chunk)); eng.qcap_alloc(n);
            eng.set_tokens(0, &pt);
            let mut p0 = 0;
            while p0 < n { let t = (n - p0).min(eng.chunk); let cb = eng.gpu.cmd(); eng.encode_prefill(&cb, p0, t, p0 + t == n, false); cb.commit(); cb.waitUntilCompleted(); p0 += t; }
            let am = |v: &[f32]| v.iter().enumerate().fold((0, f32::MIN), |b, (i, &x)| if x > b.1 { (i, x) } else { b }).0;
            let first = am(eng.logits()) as u32;
            let snap = eng.snapshot();
            let run = |toks: Option<&[u32]>| -> (Vec<u32>, Vec<Vec<f32>>, f64) {
                eng.restore(&snap);
                let (mut tok, mut ts, mut lgs) = (first, Vec::new(), Vec::new());
                let t0 = std::time::Instant::now();
                for i in 0..d {
                    if let Some(tt) = toks { tok = tt[i]; }
                    eng.set_tokens(n + i, &[tok]);
                    let cb = eng.gpu.cmd(); eng.encode_step(&cb, n + i, true, false); cb.commit(); cb.waitUntilCompleted();
                    let lg: Vec<f32> = eng.logits().iter().map(|&x| softcap(x, eng.softcap)).collect();
                    ts.push(tok); tok = am(&lg) as u32; lgs.push(lg);
                }
                (ts, lgs, t0.elapsed().as_secs_f64() * 1e3 / d as f64)
            };
            let (toks, refl, ms0) = run(None);
            let (_, again, _) = run(Some(&toks));
            let same = refl.iter().zip(&again).all(|(a, b)| a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()));
            println!("{n} prompt tokens, {d} decode steps, {ms0:.2} ms per step with the whole cache (rerun bit-identical: {same})");
            let full_mib = |keys: usize| (8 * keys * 4096) as f64 / 1048576.0;
            let lse = |v: &[f32]| { let m = v.iter().cloned().fold(f32::MIN, f32::max); m + v.iter().map(|x| (x - m).exp()).sum::<f32>().ln() };
            let nq: usize = std::env::var("INK_NQ").ok().and_then(|v| v.parse().ok()).unwrap_or(192);
            let keeps = std::env::var("INK_KEEP").unwrap_or("1.0,0.5,0.25,0.125,0.0".into());
            for mode in std::env::var("INK_MODE").unwrap_or("sum".into()).split(',') { for sum in [false, true] { for keep in keeps.split(',').map(|k| k.parse::<f64>().unwrap()) {
                let t0 = std::time::Instant::now();
                let (far, kept) = eng.prune_build(n, keep, sum, nq, mode);
                let tb = t0.elapsed().as_secs_f64();
                let (_, lg, ms) = run(Some(&toks));
                let (mut agree, mut worst, mut mean) = (0, 0f32, 0f32);
                for (a, r) in lg.iter().zip(&refl) {
                    let (l1, l2) = (lse(a), lse(r));
                    let kl: f32 = r.iter().zip(a).map(|(b, a)| { let pb = (b - l2).exp(); pb * ((b - l2) - (a - l1)) }).sum();
                    if am(a) == am(r) { agree += 1; }
                    worst = worst.max(kl); mean += kl / d as f32;
                }
                println!("score {mode:3} keep {:5.1}% of {far} far keys{}: full-attention cache {:.0} -> {:.0} MiB | argmax {agree}/{d}  KL mean {mean:.5} worst {worst:.5} | {ms:.2} ms/step (selection {tb:.1} s)",
                         keep * 100.0, if sum { " + summary key" } else { "              " }, full_mib(n + d), full_mib(kept + sum as usize + 1024 + d));
            } } }
            *eng.prune.borrow_mut() = None;
        }
        "kvscreen" => {
            let eng = Engine::load(&o.model, o.ctx);
            eng.tail.set(false);
            let tk = Tokenizer::load(&eng.g);
            let pt = tk.encode(&first_turn(&o, &o.prompt), true);
            let n = pt.len().min(eng.chunk);
            eng.reset(); eng.reserve(n + 1, false); eng.ensure_batch(n);
            eng.set_tokens(0, &pt);
            let cb = eng.gpu.cmd(); eng.encode_prefill(&cb, 0, n, false, false); cb.commit(); cb.waitUntilCompleted();
            println!("last layer, {n} keys, last 48 queries x 24 heads: share of keys within a margin of the best score");
            for (m, mean, worst) in eng.kv_screen(n, 48, &[8.0, 12.0, 17.0, 25.0]) {
                println!("  within {m:4.0} logits (weight > e^-{m:.0}): mean {:6.2}% of keys, worst head {:6.2}%", mean * 100.0, worst * 100.0);
            }
        }
        "kvdump" => {
            // dev: prefill the prompt and write the K/V payload to <ref>.swa / <ref>.full (to study its redundancy)
            let eng = Engine::load(&o.model, o.ctx);
            let tk = Tokenizer::load(&eng.g);
            let pt = tk.encode(&first_turn(&o, &o.prompt), true);
            let mut sess = Session::new(&eng, &tk);
            sess.prefill(&pt);
            let (swa, full) = eng.kv_dump(pt.len());
            std::fs::write(format!("{}.swa", o.reference), &swa).unwrap();
            std::fs::write(format!("{}.full", o.reference), &full).unwrap();
            println!("{} tokens: sliding-window payload {:.1} MiB, full-attention payload {:.1} MiB", pt.len(), swa.len() as f64 / 1048576.0, full.len() as f64 / 1048576.0);
        }
        "kpeak" => {
            let eng = Engine::load(&o.model, 4096);
            for (n, nsg) in [("kgpeak_8_0", 8), ("kgpeak_8_576", 8), ("kgpeak_8_128", 8), ("kgpeak_8_32", 8), ("kgpeak_4_0", 4), ("kgpeak_1_0", 1)] {
                println!("{n:>13}: {:5.1} TFLOPs", eng.kbench_peak(n, nsg, 1024));
            }
        }
        "kmode" => {
            let eng = Engine::load(&o.model, 4096);
            for n in ["kgmode_0_0", "kgmode_1_0", "kgmode_0_1", "kgmode_1_1"] {
                let (tf, rel, mx) = eng.kbench_mode(n, 1024);
                println!("{n}: {tf:5.1} TFLOPs   relative RMS error {rel:.2e}   max error / output RMS {mx:.2e}");
            }
        }
        "kbatch" => { let eng = Engine::load(&o.model, 4096); eng.kbench_batch_probe(); }
        "bw" => { let eng = Engine::load(&o.model, 4096); eng.bw_weights(); }
        "kbench" => {
            let eng = Engine::load(&o.model, 4096);
            if std::env::var("INK_KB_Q4").is_ok() { for (n, nr, nsg) in [("kb_dev_2_2", 2, 2), ("kb_dev_2_4", 2, 4), ("kb_dev_4_2", 4, 2),
                                 ("kb_dev_4_4", 4, 4), ("kb_dev_8_2", 8, 2), ("kb_dev_1_4", 1, 4), ("kb_blk_2_4", 2, 4), ("kb_blk_4_4", 4, 4),
                                 ("kb_blk_8_2", 8, 2), ("kb_blk_4_8", 4, 8)] {
                println!("{n:>14}: {:6.1} GB/s", eng.kbench(n, nr, nsg));
            } }
            for (n, nr, nsg) in [("k_moe_down", 2, 2), ("kd_dev_1_2", 1, 2), ("kd_dev_1_4", 1, 4), ("kd_dev_1_8", 1, 8), ("kd_dev_2_2", 2, 2),
                                 ("kd_dev_2_4", 2, 4), ("kd_dev_2_8", 2, 8), ("kd_dev_4_4", 4, 4), ("kd_tg_2_8", 2, 8)] {
                println!("{n:>14}: all {:6.1} GB/s | Q8_0 {:6.1} | Q5_0 {:6.1}", eng.kbench_down(n, nr * nsg, 32 * nsg, 0),
                         eng.kbench_down(n, nr * nsg, 32 * nsg, 8), eng.kbench_down(n, nr * nsg, 32 * nsg, 6));
            }
        }
        "run" => run(&o),
        "chat" => chat(&o),
        "multistream" => run_multistream(&o),
        "serve" => server::serve(server::ServeOpts {
            model: o.model.clone(), ctx: if o.ctx_set { o.ctx } else { 131072 }, host: o.host.clone(), port: o.port,
            aliases: if o.aliases.is_empty() { vec!["Inkling-2-Mini".into()] } else { o.aliases.clone() },
            default_effort: Some(o.default_effort.clone()), cache_mib: o.cache_mib, top_k: 128, lanes: o.lanes,
        }),
        "render" => {
            let req: serde_json::Value = serde_json::from_str(&o.prompt).expect("request JSON");
            match server::render(&req, Some(o.default_effort.as_str())) { Ok(p) => print!("{p}"), Err(e) => { eprintln!("{e}"); std::process::exit(1) } }
        }
        "persona-serve" => persona::run_persona_serve(&o.model, &o.eris, &o.ziz, &o.webui, &o.contexts, o.port, o.ctx),
        "persona-check" => persona::run_persona_check(&o.model, &o.eris, &o.ziz, o.ctx),
        "bench" => bench(&o),
        "spec" => spec(&o),
        "batch" => run_batch(&o),
        "bench-batch" => bench_batch(&o),
        "check-batch" => check_batch(&o),
        "prof-batch" => prof_batch(&o),
        "bench-offload" => {
            let eng = Engine::load(&o.model, o.ctx);
            offload::run_bench_offload(&eng, &o.policy, o.max_mem);
        }
        "kv-probe" => {
            let eng = Engine::load(&o.model, o.ctx);
            let tk = Tokenizer::load(&eng.g);
            let d = if o.n_set { o.n } else { 24 };
            kv_probe::run_kv_probe(&eng, &tk, &o.prompt, d, &o.subtest);
        }
        "bench-moe-opt" => {
            let eng = Engine::load(&o.model, o.ctx);
            let batches: Vec<usize> = o.batch.split(',').map(|s| s.trim().parse().expect("batch")).collect();
            kv256k::run_bench_moe_opt(&eng, &batches, o.max_mem);
        }
        "bench-256k" => {
            let ctx = o.ctx.max(262144);
            let eng = Engine::load(&o.model, ctx);
            let tk = Tokenizer::load(&eng.g);
            let n_inst: usize = o.batch.split(',').next().unwrap().parse().unwrap_or(64);
            kv256k::run_bench_256k(&eng, &tk, n_inst, ctx, o.topk_pages, o.kv_bits, o.max_mem);
        }
        "needle-10m" => {
            let eng = Engine::load(&o.model, 8192);
            let tk = Tokenizer::load(&eng.g);
            let eff: f32 = effort_str(&o.effort).parse().unwrap_or(0.0);
            kv256k::run_needle_1m_10m(&eng, &tk, o.topk_pages, eff, &o.subtest);
        }
        "kv-share-probe" => {
            let eng = Engine::load(&o.model, o.ctx);
            let tk = Tokenizer::load(&eng.g);
            let steps = if o.n_set { o.n } else { 32 };
            kv_share::run_kv_share_probe(&eng, &tk, steps);
        }
        _ => println!("{USAGE}"),
    }
}

fn run_batch(o: &Opts) {
    let eng = Engine::load(&o.model, o.ctx);
    let tk = Tokenizer::load(&eng.g);
    let b: usize = o.batch.split(',').next().unwrap().parse().expect("batch size");
    let n = if o.n_set { o.n } else { 256 };
    let max_mem = BatchEngine::safe_mem_limit(&eng, o.max_mem);
    let sample = if o.temp <= 0.0 { None } else { Some(SampleCfg { temp: o.temp, top_k: o.top_k, top_p: o.top_p, seed: o.seed }) };
    let need_slice = sample.is_some();
    let (results, stats) = if !o.prompts_file.is_empty() {
        let lines: Vec<String> = std::fs::read_to_string(&o.prompts_file).expect("read prompts file")
            .lines().map(|l| l.trim().to_string()).filter(|l| !l.is_empty()).collect();
        let prompts: Vec<Vec<u32>> = lines.iter().map(|p| {
            let text = if o.raw { p.clone() } else { first_turn(o, p) };
            tk.encode(&text, true)
        }).collect();
        let max_p = prompts.iter().map(|p| p.len()).max().unwrap_or(64);
        let init_full = b.min(prompts.len()) * (max_p + n).div_ceil(batch::KV_BLK);
        let init_swa = b.min(prompts.len()) * (max_p + n).div_ceil(batch::KV_BLK).min(batch::SWA_RING_BLKS);
        let mut be = BatchEngine::try_new(&eng, b.min(prompts.len()), o.ctx, init_swa, init_full, need_slice, max_mem)
            .unwrap_or_else(|e| { eprintln!("error: {e}"); std::process::exit(1) });
        be.generate_independent(&prompts, n, sample, tk.eos, true)
    } else {
        let text = if o.raw { o.prompt.clone() } else { first_turn(o, &o.prompt) };
        let toks = tk.encode(&text, true);
        let init_full = b * n.div_ceil(batch::KV_BLK);
        let init_swa = b * n.div_ceil(batch::KV_BLK).min(batch::SWA_RING_BLKS);
        let mut be = BatchEngine::try_new(&eng, b, o.ctx, init_swa, init_full, need_slice, max_mem)
            .unwrap_or_else(|e| { eprintln!("error: {e}"); std::process::exit(1) });
        be.generate_shared(&toks, b, n, sample, tk.eos, true)
    };
    if !o.quiet {
        let mut out = std::io::stdout();
        for (i, seq) in results.iter().enumerate() {
            println!("=== [{i}] ({} tokens) ===", seq.len());
            let mut r = Renderer::new(!o.hide_thinking, o.raw);
            for &t in seq { if t == tk.eos { break; } r.push(&tk, t, &mut out); }
            r.end(&mut out);
            println!();
        }
    }
    eprintln!(
        "[inkling batch] {} seqs (peak B={}) | prefill {} tok @ {:.1} tok/s ({:.1} ms) | decode {} tok in {} steps @ {:.1} tok/s ({:.2} tok/s/seq, {:.2} ms/step) | mem KV {:.0} MiB + CS {:.0} MiB + Act {:.0} MiB (cap {:.1} GiB)",
        results.len(), stats.peak_batch,
        stats.prompt_tokens, stats.prompt_tokens as f64 / stats.prompt_time.as_secs_f64().max(1e-9), stats.prompt_time.as_secs_f64() * 1e3,
        stats.gen_tokens, stats.decode_steps,
        stats.gen_tokens as f64 / stats.gen_time.as_secs_f64().max(1e-9),
        (stats.gen_tokens as f64 / stats.gen_time.as_secs_f64().max(1e-9)) / stats.peak_batch.max(1) as f64,
        stats.gen_time.as_secs_f64() * 1e3 / stats.decode_steps.max(1) as f64,
        stats.kv_bytes as f64 / 1048576.0, stats.cs_bytes as f64 / 1048576.0, stats.act_bytes as f64 / 1048576.0,
        max_mem as f64 / (1u64 << 30) as f64,
    );
}

fn bench_batch(o: &Opts) {
    let eng = Engine::load(&o.model, o.ctx);
    let tk = Tokenizer::load(&eng.g);
    let n = if o.n_set { o.n } else { 64 };
    let max_mem = BatchEngine::safe_mem_limit(&eng, o.max_mem);
    let text = if o.raw { o.prompt.clone() } else { first_turn(o, &o.prompt) };
    let base_toks = tk.encode(&text, true);
    let sizes: Vec<usize> = o.batch.split(',').map(|s| s.trim().parse().expect("batch size")).collect();
    let sample = if o.temp <= 0.0 || !std::env::args().any(|a| a == "--temp") { None } else { Some(SampleCfg { temp: o.temp, top_k: o.top_k, top_p: o.top_p, seed: o.seed }) };
    let need_slice = sample.is_some();
    let shared_mode = !o.independent;
    println!("bench-batch: prompt {} tok, gen {} tok/stream, mode={}, kv={}, sampling={}, mem_cap={:.2} GiB",
             base_toks.len(), n,
             if shared_mode { "shared-prefix" } else { "independent" },
             if eng.kv8 { "kv8" } else { "fp16" },
             if sample.is_some() { format!("temp={}", o.temp) } else { "greedy".into() },
             max_mem as f64 / (1u64 << 30) as f64);
    for &b in &sizes {
        let p_len = base_toks.len();
        let (init_swa, init_full) = if shared_mode {
            let pf = n.div_ceil(batch::KV_BLK);
            (b * pf.min(batch::SWA_RING_BLKS), b * pf)
        } else {
            let pf = (p_len + n).div_ceil(batch::KV_BLK);
            (b * pf.min(batch::SWA_RING_BLKS), b * pf)
        };
        let mut be = match BatchEngine::try_new(&eng, b, o.ctx, init_swa, init_full, need_slice, max_mem) {
            Ok(be) => be,
            Err(err) => { println!("  B={b:4} | SKIPPED ({err})"); continue; }
        };
        let (_, stats) = if shared_mode {
            be.generate_shared(&base_toks, b, n, sample, tk.eos, false)
        } else {
            // Create B slightly distinct prompts of the same length so routing diverges realistically
            let prompts: Vec<Vec<u32>> = (0..b).map(|i| {
                let mut v = base_toks.clone();
                let vl = v.len();
                if vl > 4 { v[vl - 2] = 1000 + ((i * 7919) % 50000) as u32; }
                v
            }).collect();
            be.generate_independent(&prompts, n, sample, tk.eos, false)
        };
        let agg = stats.gen_tokens as f64 / stats.gen_time.as_secs_f64();
        let per = agg / b as f64;
        let ms_step = stats.gen_time.as_secs_f64() * 1e3 / stats.decode_steps.max(1) as f64;
        let pf_tps = stats.prompt_tokens as f64 / stats.prompt_time.as_secs_f64().max(1e-9);
        println!("  B={b:4} | prefill {:6} tok @ {:7.1} tok/s ({:6.1} ms) | decode {:6} tok: {:7.1} ms ({:6.2} ms/step) -> {:7.1} tok/s ({:5.2}/seq) | KV {:5.0} + CS {:4.0} + Act {:3.0} MiB",
                 stats.prompt_tokens, pf_tps, stats.prompt_time.as_secs_f64() * 1e3,
                 stats.gen_tokens, stats.gen_time.as_secs_f64() * 1e3, ms_step, agg, per,
                 stats.kv_bytes as f64 / 1048576.0, stats.cs_bytes as f64 / 1048576.0, stats.act_bytes as f64 / 1048576.0);
        drop(be);
    }
}

fn check_batch(o: &Opts) {
    let eng = Engine::load(&o.model, o.ctx);
    let max_mem = BatchEngine::safe_mem_limit(&eng, o.max_mem);
    let toks: Vec<u32> = std::fs::read_to_string(format!("{}.tokens", o.reference)).unwrap().lines().map(|l| l.trim().parse().unwrap()).collect();
    let raw = std::fs::read(format!("{}.logits", o.reference)).unwrap();
    let nv = eng.n_vocab;
    let reflog: Vec<f32> = raw.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
    let first_ref = toks.len() - reflog.len() / nv;
    let am = |v: &[f32]| v.iter().enumerate().fold((0, f32::MIN), |b, (i, &x)| if x > b.1 { (i, x) } else { b }).0;
    let lse = |v: &[f32]| { let m = v.iter().cloned().fold(f32::MIN, f32::max); m + v.iter().map(|x| (x - m).exp()).sum::<f32>().ln() };

    let b_test: usize = o.batch.split(',').next().unwrap().parse().unwrap_or(8).max(4);
    if toks.len() <= 200 {
        println!("=== check-batch Test 1: Independent paged decode (B={b_test}, checking stream 0 & stream {}) ===", b_test - 1);
        let init_p = b_test * toks.len().div_ceil(batch::KV_BLK) + 16;
        let mut be = BatchEngine::try_new(&eng, b_test, o.ctx, init_p.min(b_test * batch::SWA_RING_BLKS + 16), init_p, true, max_mem).unwrap();
        let mut seqs = be.make_seq_slots(b_test, false);
        let (mut agree0, mut agree_last, mut worst_kl, mut worst_pos) = (0usize, 0usize, 0f32, 0usize);
        for pos in 0..toks.len() {
            for (b, s) in seqs.iter_mut().enumerate() {
                s.next_tok = if b == 0 || b == b_test - 1 { toks[pos] } else { 1000 + ((b * 997 + pos * 31) % 30000) as u32 };
            }
            let lgs = be.step_logits(&mut seqs);
            if pos < first_ref { continue; }
            let r = &reflog[(pos - first_ref) * nv..(pos - first_ref + 1) * nv];
            let l2 = lse(r);
            for &(si, tag) in &[(0usize, 0usize), (b_test - 1, 1usize)] {
                let lg: Vec<f32> = lgs[si].iter().map(|&x| softcap(x, eng.softcap)).collect();
                let (a1, a2) = (am(&lg), am(r));
                let l1 = lse(&lg);
                let kl: f32 = r.iter().zip(&lg).map(|(b, a)| { let pb = (b - l2).exp(); pb * ((b - l2) - (a - l1)) }).sum();
                if tag == 0 && a1 == a2 { agree0 += 1; }
                if tag == 1 && a1 == a2 { agree_last += 1; }
                if kl > worst_kl { worst_kl = kl; worst_pos = pos; }
            }
        }
        let nchk = toks.len() - first_ref;
        println!("  stream 0 argmax {agree0}/{nchk}, stream {} argmax {agree_last}/{nchk}, worst KL {worst_kl:.6} (at pos {worst_pos})", b_test - 1);
    } else {
        println!("=== check-batch Test 1: skipped step-by-step ({} toks > 200); covered by Tests 2 & 3 ===", toks.len());
    }

    let p_len_t2 = if first_ref > 0 { first_ref } else { toks.len() / 2 };
    println!("=== check-batch Test 2: Shared-prefix cascade attention (prefix={p_len_t2}, B={b_test}) ===");
    {
        let rem = toks.len() - p_len_t2;
        let init_p = b_test * rem.div_ceil(batch::KV_BLK) + 16;
        let mut be = BatchEngine::try_new(&eng, b_test, o.ctx, init_p.min(b_test * batch::SWA_RING_BLKS + 16), init_p, true, max_mem).unwrap();
        be.set_prefix(&toks[..p_len_t2]);
        let mut seqs = be.make_seq_slots(b_test, true);
        let (mut agree, mut worst_kl, mut worst_pos, mut nchk) = (0usize, 0f32, 0usize, 0usize);
        for pos in p_len_t2..toks.len() {
            for (b, s) in seqs.iter_mut().enumerate() {
                s.next_tok = if b == 0 { toks[pos] } else { 2000 + ((b * 733 + pos * 17) % 30000) as u32 };
            }
            let lgs = be.step_logits(&mut seqs);
            if pos < first_ref { continue; }
            let r = &reflog[(pos - first_ref) * nv..(pos - first_ref + 1) * nv];
            let lg: Vec<f32> = lgs[0].iter().map(|&x| softcap(x, eng.softcap)).collect();
            let (a1, a2) = (am(&lg), am(r));
            let (l1, l2) = (lse(&lg), lse(r));
            let kl: f32 = r.iter().zip(&lg).map(|(b, a)| { let pb = (b - l2).exp(); pb * ((b - l2) - (a - l1)) }).sum();
            if a1 == a2 { agree += 1; }
            if kl > worst_kl { worst_kl = kl; worst_pos = pos; }
            nchk += 1;
        }
        println!("  shared-prefix cascade argmax {agree}/{nchk}, worst KL {worst_kl:.6} (at pos {worst_pos})");
    }

    println!("=== check-batch Test 3: Packed multi-prompt prefill + decode (B={b_test}) ===");
    {
        let p_len = (toks.len() - 1).max(1);
        let pf = toks.len().div_ceil(batch::KV_BLK);
        let mut be = BatchEngine::try_new(&eng, b_test, o.ctx, b_test * pf.min(batch::SWA_RING_BLKS) + 32, b_test * pf + 32, true, max_mem).unwrap();
        let mut alt_prompts: Vec<Vec<u32>> = Vec::with_capacity(b_test);
        for b in 0..b_test {
            if b == 0 || b == b_test - 1 { alt_prompts.push(toks[..p_len].to_vec()); }
            else { alt_prompts.push((0..((p_len / 2).min(256) + b * 3).max(5)).map(|i| 1500 + ((b * 101 + i * 29) % 20000) as u32).collect()); }
        }
        let items: Vec<(usize, &[u32], usize)> = alt_prompts.iter().enumerate().map(|(i, v)| (i, v.as_slice(), 4)).collect();
        let (mut seqs, _, _) = be.prefill_packed(&items, None);
        let r_pre = &reflog[(p_len - 1 - first_ref) * nv..(p_len - first_ref) * nv];
        let ref_tok_pre = am(r_pre) as u32;
        println!("  packed prefill next_tok: stream 0 = {} (ref {}), stream {} = {} (ref {})",
                 seqs[0].next_tok, ref_tok_pre, b_test - 1, seqs[b_test - 1].next_tok, ref_tok_pre);
        seqs[0].next_tok = toks[p_len];
        seqs[b_test - 1].next_tok = toks[p_len];
        let lgs = be.step_logits(&mut seqs);
        let r = &reflog[(p_len - first_ref) * nv..(p_len + 1 - first_ref) * nv];
        let l2 = lse(r);
        for &si in &[0usize, b_test - 1] {
            let lg: Vec<f32> = lgs[si].iter().map(|&x| softcap(x, eng.softcap)).collect();
            let (a1, a2) = (am(&lg), am(r));
            let l1 = lse(&lg);
            let kl: f32 = r.iter().zip(&lg).map(|(b, a)| { let pb = (b - l2).exp(); pb * ((b - l2) - (a - l1)) }).sum();
            println!("  after packed prefill, decode step stream {si}: argmax {a1} ref {a2} {} KL {kl:.6}", if a1 == a2 { "OK" } else { "XX" });
        }
    }

    println!("=== check-batch Test 4: Fused register-argmax & GPU top-k/top-p sampler (B={b_test}) ===");
    {
        let p_len = p_len_t2.min(toks.len() - 1);
        let mut be = BatchEngine::try_new(&eng, b_test, o.ctx, b_test * 2 + 16, b_test * 2 + 16, true, max_mem).unwrap();
        be.set_prefix(&toks[..p_len]);
        // Compare step_tokens(None) vs step_logits argmax on the exact same state
        let mut s_ref = be.make_seq_slots(b_test, true);
        for (b, s) in s_ref.iter_mut().enumerate() { s.next_tok = if b == 0 { toks[p_len] } else { 3000 + (b * 137) as u32 }; }
        let lgs = be.step_logits(&mut s_ref);
        let ref_am: Vec<u32> = lgs.iter().map(|v| am(v) as u32).collect();
        drop(be);

        let mut be2 = BatchEngine::try_new(&eng, b_test, o.ctx, b_test * 2 + 16, b_test * 2 + 16, true, max_mem).unwrap();
        be2.set_prefix(&toks[..p_len]);
        let mut s_am = be2.make_seq_slots(b_test, true);
        for (b, s) in s_am.iter_mut().enumerate() { s.next_tok = if b == 0 { toks[p_len] } else { 3000 + (b * 137) as u32 }; }
        let fused_am = be2.step_tokens(&mut s_am, None);
        let match_am = fused_am.iter().zip(&ref_am).filter(|(a, b)| a == b).count();
        println!("  fused k_lmhead_argmax exact match: {match_am}/{b_test} (stream 0: {} vs {})", fused_am[0], ref_am[0]);

        let sc = SampleCfg { temp: 1.0, top_k: 64, top_p: 0.95, seed: 42 };
        let sampled = be2.step_tokens(&mut s_am, Some(sc));
        let in_range = sampled.iter().all(|&t| (t as usize) < nv);
        let mut uniq = sampled.clone(); uniq.sort(); uniq.dedup();
        println!("  GPU top-k/top-p sampler: all in [0..{nv}) = {in_range}, unique tokens = {}/{b_test} {:?}", uniq.len(), &sampled[..b_test.min(8)]);
    }
}

fn prof_batch(o: &Opts) {
    let eng = Engine::load(&o.model, o.ctx);
    let b: usize = o.batch.split(',').next().unwrap().parse().expect("batch size");
    let ctx_pos = if o.n_set { o.n } else { 256 };
    let shared = o.shared || !o.independent;
    let max_mem = BatchEngine::safe_mem_limit(&eng, o.max_mem);
    let sample = if std::env::args().any(|a| a == "--temp") && o.temp > 0.0 {
        Some(SampleCfg { temp: o.temp, top_k: o.top_k, top_p: o.top_p, seed: o.seed })
    } else { None };
    let suf_pos = if shared { 16usize } else { ctx_pos.max(16) };
    let pages_full = b * (suf_pos + 1).div_ceil(batch::KV_BLK) + 16;
    let pages_swa = b * (suf_pos + 1).div_ceil(batch::KV_BLK).min(batch::SWA_RING_BLKS) + 16;
    let mut be = BatchEngine::try_new(&eng, b, o.ctx, pages_swa, pages_full, sample.is_some(), max_mem)
        .unwrap_or_else(|e| { eprintln!("error: {e}"); std::process::exit(1) });
    be.profile_decode(b, ctx_pos, shared, sample);
}

fn run_multistream(o: &Opts) {
    let eng = Engine::load(&o.model, 64);
    let tk = Tokenizer::load(&eng.g);
    let adapter = MsAdapter::load(&eng, &o.adapter).unwrap_or_else(|e| {
        eprintln!("error: {e}");
        std::process::exit(1);
    });
    let sil = adapter.silence_id;
    let eom = adapter.eom_id;
    let nf = adapter.native_framing;
    let pre = adapter.preamble.clone();
    let mut ms = MsEngine::new(&eng, adapter, o.max_kv);
    if nf && !pre.is_empty() {
        ms.warm_preamble(&tk.encode(&pre, true));
    }
    let temp = if o.temp_set { o.temp } else { 0.0 };
    let mut sampler = MsSamplerCfg::new(temp, o.top_k, o.top_p, o.silence_penalty, o.seed);

    let enc_u = |s: &str| -> Vec<u32> {
        let mut v = if nf {
            tk.encode(&format!("<|message_user|><|content_text|>{s}"), true)
        } else {
            tk.encode(s, true)
        };
        v.push(eom);
        v
    };

    let mut q: [VecDeque<u32>; 3] = [VecDeque::new(), VecDeque::new(), VecDeque::new()];
    for t in enc_u(&o.prompt) { q[CH_USER_IN].push_back(t); }

    let mut int_toks: Option<Vec<u32>> = if !o.interrupt.is_empty() {
        Some(enc_u(&o.interrupt))
    } else {
        None
    };

    let mut peer_scheduled: Option<(u32, Vec<u32>)> = None;
    let mut peer_buf: Vec<u32> = Vec::new();
    let mut out_toks: [Vec<u32>; 4] = Default::default();
    let mut idle_ticks = 0usize;
    let mut total_ms = 0.0f64;
    let mut ran_ticks = 0usize;

    for tick in 0..o.ticks as u32 {
        if tick == o.interrupt_at {
            if let Some(vt) = int_toks.take() {
                for t in vt { q[CH_USER_IN].push_back(t); }
            }
        }
        if let Some((at, _)) = &peer_scheduled {
            if tick >= *at {
                let (_, vt) = peer_scheduled.take().unwrap();
                for t in vt { q[CH_AGENT_IN].push_back(t); }
            }
        }
        let inputs = [q[0].pop_front(), q[1].pop_front(), q[2].pop_front()];
        let res = ms.step_tick(inputs, &mut sampler);
        total_ms += res.elapsed_ms;
        ran_ticks += 1;

        for i in 0..4 {
            if res.emitted[i] != sil {
                out_toks[i].push(res.emitted[i]);
            }
        }
        // Optional auto-peer response for CLI testing
        if !o.peer_kv.is_empty() && res.emitted[2] != sil {
            if res.emitted[2] == eom {
                let req_bytes: Vec<u8> = peer_buf.iter().flat_map(|&t| tk.decode_bytes(t)).collect();
                let req = String::from_utf8_lossy(&req_bytes).to_ascii_lowercase();
                let mut reply = String::new();
                for pair in o.peer_kv.split(',') {
                    if let Some((k, v)) = pair.trim().split_once('=') {
                        if req.contains(&k.trim().to_ascii_lowercase()) {
                            reply = format!("{}={}", k.trim(), v.trim());
                            break;
                        }
                    }
                }
                if reply.is_empty() { reply = o.peer_kv.split(',').next().unwrap_or("ok").trim().to_string(); }
                let mut rt = tk.encode(&reply, true);
                rt.push(eom);
                peer_scheduled = Some((tick + 6, rt));
                peer_buf.clear();
            } else {
                peer_buf.push(res.emitted[2]);
            }
        }

        let any_act = inputs.iter().any(|x| x.is_some()) || res.emitted.iter().any(|&t| t != sil);
        if any_act || q.iter().any(|x| !x.is_empty()) || int_toks.is_some() || peer_scheduled.is_some() {
            idle_ticks = 0;
        } else {
            idle_ticks += 1;
            if idle_ticks >= 8 { break; }
        }
    }

    let names = ["thinking", "user_output", "agent_msg_output", "tool_calls"];
    for i in 0..4 {
        let bytes: Vec<u8> = out_toks[i].iter().flat_map(|&t| tk.decode_bytes(t)).collect();
        let text = String::from_utf8_lossy(&bytes);
        println!("[{:16}] ({:3} tok): {}", names[i], out_toks[i].len(), text);
    }
    let avg_ms = total_ms / ran_ticks.max(1) as f64;
    eprintln!(
        "[multistream] {} ticks @ {:.1} ticks/s ({:.1} ms/tick) | non-silent KV {} | GPU working {:.1} MiB",
        ran_ticks,
        1000.0 / avg_ms.max(0.01),
        avg_ms,
        ms.kv_ticks.len(),
        ms.mem_bytes() as f64 / (1 << 20) as f64
    );
}
