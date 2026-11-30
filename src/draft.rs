//! DSpark speculative decoding for Inkling 2 Mini: a draft/verify loop.
//!
//! The draft is the `dflash`-architecture block drafter (unsloth `dspark-Inkling-2-Mini-*.gguf`,
//! llama.cpp PR #32218 semantics): a 3-layer transformer that reads four tap rows of the target's
//! hidden states (layer-executions 5/23/41 + the normalised final row), runs a non-causal 8-row
//! block [anchor, mask x 7] over its own injected K/V cache, and predicts the next tokens with a
//! small recurrent Markov head (rank 256). The drafter borrows the target's token embeddings and
//! output matrix (both are absent from the draft GGUF).
//!
//! Layout conventions (all f32 offsets into the draft arena unless noted):
//! - taps from the target: engine `taps` buffer, [4][taps_rows][DE], row j = position p0+j.
//! - draft K/V cache: `kv` buffer, per layer [K | V][max_ctx][DHK][DHD] halves; the transient
//!   block K/V lives right after the three layers' caches.
//! - the draft arena holds the 8-row block activations, the lm-head logits, the Markov head
//!   scratch and the injection scratch (up to `INJ` positions per command).

use crate::engine::{Engine, EmbedArgs, GSeg, GemmArgs, MvArgs, QW, Seg};
use crate::gguf::{Gguf, T_BF16, T_F32, Value};
use crate::metal::{Buf, Enc};
use objc2_metal::{MTLBuffer, MTLCommandBuffer};
use std::time::{Duration, Instant};

pub const DE: usize = 2304;
pub const DH: usize = 24;
pub const DHK: usize = 8;
pub const DHD: usize = 128;
pub const DFF: usize = 9216;
pub const DBLK: usize = 8;       // block size (anchor + 7 masks)
pub const DRANK: usize = 256;    // markov recurrent rank
pub const DVOCAB: usize = 200058; // tokenizer ids (draft vocabulary)
pub const VPAD: usize = 201024;  // padded target vocabulary rows (lm head)
pub const DSWA: usize = 1025;    // sliding-window keys (anchor + 1024 before it)
pub const RING: usize = 9;       // f_rnn ring slots (block size + 1)
pub const INJ: usize = 64;       // injected positions per command
pub const PCHUNK: usize = 64;    // tap-enabled prompt prefill chunk
pub const EOS: u32 = 200006;     // tokenizer.ggml.eos_token_id

// ----------------------------------------------------------------------------- kernel args (mirror draft.metal)

#[repr(C)] #[derive(Clone, Copy, Default)]
pub struct DsparkRmsArgs { pub in_off: u32, pub out_off: u32, pub norm_off: u32, pub n: u32, pub T: u32, pub istride: u32, pub ostrate: u32, pub pad: u32, pub eps: f32 }
#[repr(C)] #[derive(Clone, Copy, Default)]
pub struct DsparkRopeArgs { pub off: u32, pub T: u32, pub heads: u32, pub P0: u32 }
#[repr(C)] #[derive(Clone, Copy, Default)]
pub struct DsparkAttnArgs { pub q_off: u32, pub out_off: u32, pub kctx_off: u32, pub vctx_off: u32, pub kblk_off: u32, pub vblk_off: u32, pub n_ctx: u32, pub n_blk: u32, pub kstride: u32, pub pad: u32 }
#[repr(C)] #[derive(Clone, Copy, Default)]
pub struct DsparkMixArgs { pub taps_off: u32, pub out_off: u32, pub mix_off: u32, pub norm_off: u32, pub T: u32, pub pad: u32, pub eps: f32 }
#[repr(C)] #[derive(Clone, Copy, Default)]
pub struct DsparkKVStoreArgs { pub k_off: u32, pub v_off: u32, pub kvk_off: u32, pub kvv_off: u32, pub kc_norm_off: u32, pub T: u32, pub P0: u32, pub pad: u32, pub eps: f32 }
#[repr(C)] #[derive(Clone, Copy, Default)]
pub struct DsparkBlockKVArgs { pub k_off: u32, pub v_off: u32, pub kb_off: u32, pub vb_off: u32, pub k_norm_off: u32, pub T: u32, pub P0: u32, pub pad: u32, pub eps: f32 }
#[repr(C)] #[derive(Clone, Copy, Default)]
pub struct DsparkMaskArgs { pub mask_off: u32, pub out_off: u32 }
#[repr(C)] #[derive(Clone, Copy, Default)]
pub struct DsparkSiluArgs { pub gate_off: u32, pub up_off: u32, pub out_off: u32, pub n: u32 }
#[repr(C)] #[derive(Clone, Copy, Default)]
pub struct DsparkAddArgs { pub x_off: u32, pub y_off: u32, pub out_off: u32, pub n: u32 }
#[repr(C)] #[derive(Clone, Copy, Default)]
pub struct DsparkGatherArgs { pub w_off: u32, pub idx_slot: u32, pub out_off: u32, pub n: u32 }
#[repr(C)] #[derive(Clone, Copy, Default)]
pub struct DsparkJointArgs { pub state_off: u32, pub w1_off: u32, pub hidden_off: u32, pub ctx_off: u32, pub out_off: u32 }
#[repr(C)] #[derive(Clone, Copy, Default)]
pub struct DsparkRnnArgs { pub j_off: u32, pub state_off: u32, pub markov_off: u32 }
#[repr(C)] #[derive(Clone, Copy, Default)]
pub struct DsparkAddCapArgs { pub base_off: u32, pub bias_off: u32, pub n: u32, pub pad: u32, pub softcap: f32 }
#[repr(C)] #[derive(Clone, Copy, Default)]
pub struct DsparkRingArgs { pub src_off: u32, pub ring_off: u32, pub T: u32, pub P0: u32 }

// ----------------------------------------------------------------------------- weights

#[derive(Clone, Copy)]
pub struct DLayer {
    pub swa: bool,
    pub wq: QW, pub wk: QW, pub wv: QW, pub wo: QW,
    pub wkc: QW, pub wvc: QW,
    pub attn_norm: u32, pub ctx_norm: u32, pub ffn_norm: u32,
    pub q_norm: u32, pub k_norm: u32, pub kc_norm: u32,
    pub ctx_mix: u32,
    pub wgate: QW, pub wup: QW, pub wdown: QW,
}

fn qw(g: &Gguf, name: &str) -> QW {
    let t = g.tensor(name);
    let rb = t.row_bytes();
    QW { off: t.file_off, row_bytes: rb as u32, ty: t.ty, rows: t.ne[1] as u32, k: t.ne[0] as u32, expert_bytes: rb * t.ne[1] }
}

#[derive(Default)]
struct Pb { data: Vec<u8> }
impl Pb {
    fn align(&mut self) { while self.data.len() % 256 != 0 { self.data.push(0); } }
    fn f32(&mut self, g: &Gguf, name: &str) -> u32 {
        self.align();
        let off = self.data.len() as u32;
        let t = g.tensor(name);
        assert_eq!(t.ty, T_F32, "{name}");
        self.data.extend_from_slice(g.bytes(t));
        off
    }
    fn bf16(&mut self, g: &Gguf, name: &str) -> QW {
        self.align();
        let off = self.data.len() as u32;
        let t = g.tensor(name);
        assert_eq!(t.ty, T_BF16, "{name} (stored bf16, copied as-is)");
        self.data.extend_from_slice(g.bytes(t));
        QW { off: off as u64, row_bytes: t.row_bytes() as u32, ty: T_BF16, rows: t.ne[1] as u32, k: t.ne[0] as u32, expert_bytes: 0 }
    }
}

// ----------------------------------------------------------------------------- arena

#[derive(Clone, Copy)]
pub struct DArena {
    pub x: u32, pub nx: u32, pub q: u32, pub k: u32, pub v: u32, pub attn: u32, pub woh: u32, pub fin: u32,
    pub g: u32, pub u: u32, pub h: u32, pub fout: u32, pub hidden: u32,
    pub joint: u32, pub jout: u32, pub state: u32, pub markov: u32, pub w1: u32,
    pub bias: u32, pub base: u32, pub ring: u32, pub ix: u32, pub kp: u32, pub vp: u32, pub taps_in: u32, pub amax: u32,
    pub total: u32,
}
impl DArena {
    fn new() -> DArena {
        let mut o = 0u32;
        let mut take = |n: usize| { let r = o; o += ((n + 63) / 64 * 64) as u32; r };
        let x = take(DBLK * DE);
        let nx = take(DBLK * DE);
        let q = take(DBLK * DH * DHD);
        let k = take(DBLK * DHK * DHD);
        let v = take(DBLK * DHK * DHD);
        let attn = take(DBLK * DH * DHD);
        let woh = take(DBLK * DE);
        let fin = take(DBLK * DE);
        let g = take(DBLK * DFF);
        let u = take(DBLK * DFF);
        let h = take(DBLK * DFF);
        let fout = take(DBLK * DE);
        let hidden = take(DBLK * DE);
        let joint = take(2 * DRANK + 2 * DE);
        let jout = take(3 * DRANK);
        let state = take(DRANK);
        let markov = take(DRANK);
        let w1 = take(DRANK);
        let bias = take(DVOCAB);
        let base = take(DBLK * VPAD);
        let ring = take(RING * DE);
        let ix = take(INJ * DE);
        let kp = take(INJ * DHK * DHD);
        let vp = take(INJ * DHK * DHD);
        let taps_in = take(4 * INJ * DE);
        let amax = take(2 * 256);
        DArena { x, nx, q, k, v, attn, woh, fin, g, u, h, fout, hidden, joint, jout, state, markov, w1, bias, base, ring, ix, kp, vp, taps_in, amax, total: o }
    }
}

// ----------------------------------------------------------------------------- the draft

pub struct Draft<'a> {
    pub eng: &'a Engine,
    pub g: Gguf,
    /// draft file mapped nocopy: the Q8_0 projections live here (buffer 0 when not reading the target's)
    pub w: Buf,
    /// BF16 + F32 weights (norms, mixes, markov head) (buffer 1)
    pub pb: Buf,
    /// per-layer K/V caches: [layer][K|V][max_ctx][DHK][DHD] halves, then the block K/V scratch
    pub kv: Buf,
    /// activation arena (buffer 2)
    pub act: Buf,
    /// token scratch, 16 ints: [0] = anchor, [1..=D] = draft proposals (buffers 6/7)
    pub idx: Buf,
    pub layers: [DLayer; 3],
    pub token_embd_norm: u32, pub output_norm: u32, pub mask_embd: u32,
    pub markov_ctx_mix: u32, pub markov_ctx_norm: u32,
    pub markov_w1: QW, pub markov_w2: QW, pub markov_w2_b: u32,
    pub joint_proj: QW, pub joint_proj_b: u32,
    pub ar: DArena,
    pub max_ctx: usize,
    pub eps: f32,
    pub softcap: f32,
    kv_layer: [usize; 3],       // byte offsets of each layer's K cache (V at +half), within a lane
    kv_blk_k: usize, kv_blk_v: usize,
    lane_stride: usize,                       // bytes of K/V per lane
    lane: std::cell::Cell<usize>,             // which lane's draft KV inject/propose address
}

impl<'a> Draft<'a> {
    pub fn load(eng: &'a Engine, path: &str, max_ctx: usize) -> Draft<'a> { Self::load_lanes(eng, path, max_ctx, 1) }
    /// `load` with `lanes` independent draft K/V caches (the fleet's concurrent sessions). Each lane's cache is the
    /// same layout; select with `set_lane` before `inject`/`propose`.
    pub fn load_lanes(eng: &'a Engine, path: &str, max_ctx: usize, lanes: usize) -> Draft<'a> {
        let g = Gguf::open(path).expect("open draft gguf");
        let arch = match &g.kv["general.architecture"] { Value::S(s) => s.clone(), _ => String::new() };
        assert_eq!(arch, "dflash", "unsupported draft architecture {arch}");
        assert_eq!(g.u("dflash.embedding_length") as usize, DE, "draft embedding_length");
        assert_eq!(g.u("dflash.block_count") as usize, 3, "draft block_count");
        assert_eq!(g.u("dflash.attention.head_count") as usize, DH, "draft head_count");
        assert_eq!(g.u("dflash.attention.head_count_kv") as usize, DHK, "draft head_count_kv");
        assert_eq!(g.u("dflash.attention.key_length") as usize, DHD, "draft key_length");
        assert_eq!(g.u("dflash.feed_forward_length") as usize, DFF, "draft feed_forward_length");
        assert_eq!(g.u("dflash.block_size") as usize, DBLK, "draft block_size");
        assert_eq!(g.u("dflash.attention.sliding_window") as usize, DSWA, "draft sliding_window");
        let swa_pat = match &g.kv["dflash.attention.sliding_window_pattern"] { Value::AB(v) => v.clone(), _ => panic!("draft swa pattern") };
        assert_eq!(swa_pat.len(), 3);
        let eps = g.f("dflash.attention.layer_norm_rms_epsilon") as f32;
        let softcap = g.f("dflash.final_logit_softcapping") as f32;
        assert!(softcap > 0.0, "draft needs a positive logit softcap");
        assert_eq!(g.u("dflash.rope.dimension_count") as usize, DHD);

        let w = eng.gpu.buffer_nocopy(g.map, g.map_len);
        let mut pb = Pb::default();
        let mut layers: [DLayer; 3] = [DLayer { swa: false, wq: QW::default(), wk: QW::default(), wv: QW::default(), wo: QW::default(),
            wkc: QW::default(), wvc: QW::default(), attn_norm: 0, ctx_norm: 0, ffn_norm: 0, q_norm: 0, k_norm: 0, kc_norm: 0, ctx_mix: 0,
            wgate: QW::default(), wup: QW::default(), wdown: QW::default() }; 3];
        for i in 0..3 {
            let n = |s: &str| format!("blk.{i}.{s}");
            let l = &mut layers[i];
            l.swa = swa_pat[i];
            l.wq = qw(&g, &n("attn_q.weight")); l.wk = qw(&g, &n("attn_k.weight")); l.wv = qw(&g, &n("attn_v.weight")); l.wo = qw(&g, &n("attn_output.weight"));
            l.wkc = qw(&g, &n("attn_k_ctx.weight")); l.wvc = qw(&g, &n("attn_v_ctx.weight"));
            for w in [&l.wq, &l.wk, &l.wv, &l.wo, &l.wkc, &l.wvc] { assert_eq!(w.ty, crate::gguf::T_Q8_0, "draft projection type"); }
            l.attn_norm = pb.f32(&g, &n("attn_norm.weight"));
            l.ctx_norm = pb.f32(&g, &n("ctx_norm.weight"));
            l.ffn_norm = pb.f32(&g, &n("ffn_norm.weight"));
            l.q_norm = pb.f32(&g, &n("attn_q_norm.weight"));
            l.k_norm = pb.f32(&g, &n("attn_k_norm.weight"));
            l.kc_norm = pb.f32(&g, &n("attn_k_ctx_norm.weight"));
            l.ctx_mix = pb.f32(&g, &n("ctx_mix.weight"));
            l.wgate = qw(&g, &n("ffn_gate.weight")); l.wup = qw(&g, &n("ffn_up.weight")); l.wdown = qw(&g, &n("ffn_down.weight"));
            for w in [&l.wgate, &l.wup, &l.wdown] { assert_eq!(w.ty, crate::gguf::T_Q8_0, "draft ffn type"); }
        }
        let token_embd_norm = pb.f32(&g, "token_embd_norm.weight");
        let output_norm = pb.f32(&g, "output_norm.weight");
        let mask_embd = pb.f32(&g, "mask_embd.weight");
        let markov_ctx_mix = pb.f32(&g, "markov_ctx_mix.weight");
        let markov_ctx_norm = pb.f32(&g, "markov_ctx_norm.weight");
        let markov_w1 = pb.bf16(&g, "markov_w1.weight");
        let markov_w2 = pb.bf16(&g, "markov_w2.weight");
        let markov_w2_b = pb.f32(&g, "markov_w2.bias");
        let joint_proj = pb.bf16(&g, "joint_proj.weight");
        let joint_proj_b = pb.f32(&g, "joint_proj.bias");
        assert!(markov_w1.rows as usize == DVOCAB && markov_w1.k as usize == DRANK, "markov_w1 shape");
        assert!(markov_w2.rows as usize == DVOCAB && markov_w2.k as usize == DRANK, "markov_w2 shape");
        assert!(joint_proj.rows as usize == 3 * DRANK && joint_proj.k as usize == 2 * DRANK + 2 * DE, "joint_proj shape");
        let pbuf = eng.gpu.buffer_with(&pb.data);
        let ar = DArena::new();
        let act = eng.gpu.buffer(ar.total as usize * 4);
        let kv_layer = [0usize, 2 * max_ctx * DHK * DHD * 2, 4 * max_ctx * DHK * DHD * 2];
        let lane_stride = 6 * max_ctx * DHK * DHD * 2;
        let kv_blk_k = lanes.max(1) * lane_stride;              // shared block scratch after all lanes
        let kv_blk_v = kv_blk_k + DBLK * DHK * DHD * 2;
        let kv = eng.gpu.buffer(kv_blk_v + DBLK * DHK * DHD * 2);
        let idx = eng.gpu.buffer(16 * 4);
        eprintln!("[draft] loaded {} ({:.0} MiB) in {:.2?}", path.rsplit('/').next().unwrap_or(path),
            pb.data.len() as f64 / 1048576.0, Instant::now().elapsed());
        Draft { eng, g, w, pb: pbuf, kv, act, idx, layers, token_embd_norm, output_norm, mask_embd,
                lane_stride, lane: std::cell::Cell::new(0),
                markov_ctx_mix, markov_ctx_norm, markov_w1, markov_w2, markov_w2_b, joint_proj, joint_proj_b,
                ar, max_ctx, eps, softcap, kv_layer, kv_blk_k, kv_blk_v }
    }

    /// Address lane `l`'s draft K/V cache in the next `inject`/`propose`.
    pub fn set_lane(&self, l: usize) { self.lane.set(l); }

    fn bind(&self, e: &Enc, eng_w: bool) {
        e.buf(if eng_w { &self.eng.w } else { &self.w }, 0, 0);
        e.buf(&self.pb, 0, 1);
        e.buf(&self.act, 0, 2);
        e.buf(&self.kv, 0, 3);
        e.buf(&self.eng.cs, 0, 4);   // unused by plain epilogues; bound to satisfy the kernels
        e.buf(&self.idx, 0, 6);
        e.buf(&self.idx, 0, 7);
    }

    fn go<T>(&self, e: &Enc, pso: &str, args: &T, grid: (usize, usize, usize), tg: usize) {
        e.pso(&self.eng.gpu.pso(pso));
        e.bytes(args, 5);
        e.dispatch(grid, tg);
        e.barrier();
    }

    /// batched decode matvecs (Q4_K/Q6_K from the bound W, BF16 from PB)
    fn dmv(&self, e: &Enc, segs: &[Seg]) {
        let mut a = MvArgs { nseg: segs.len() as u32, eps: self.eps, ..Default::default() };
        let mut tg = 0u32;
        for (i, s) in segs.iter().enumerate() {
            a.seg[i] = *s;
            a.seg[i].tg_start = tg;
            tg += s.nrows.div_ceil(8);
        }
        e.pso(&self.eng.gpu.pso("k_mv"));
        e.bytes(&a, 5);
        e.dispatch((tg as usize, 1, 1), 128);
        e.barrier();
    }

    /// batched GEMM over `t` token rows (Q8_0/BF16 weights, f32 in/out)
    fn dgemm(&self, e: &Enc, segs: &[GSeg], t: usize) {
        let mut a = GemmArgs { nseg: segs.len() as u32, t: t as u32, ..Default::default() };
        let mut tiles = 0u32;
        for (i, sg) in segs.iter().enumerate() { a.seg[i] = *sg; a.seg[i].tile_start = tiles; tiles += sg.nrows.div_ceil(64); }
        e.pso(&self.eng.gpu.pso("k_gemm"));
        e.bytes(&a, 5);
        e.dispatch((tiles as usize, t.div_ceil(32).max(1), 1), 128);
        e.barrier();
    }

    fn argmax(&self, e: &Enc, logits_off: u32, out_index: u32) {
        let nparts = 128u32;
        let am = crate::engine::ArgmaxArgs { logits_off, n: DVOCAB as u32, part_off: self.ar.amax, nparts, out_index, pad: [0; 3] };
        self.go(e, "k_argmax1", &am, (nparts as usize, 1, 1), 1024);
        self.go(e, "k_argmax2", &am, (1, 1, 1), 32);
    }

    fn rms(&self, e: &Enc, in_off: u32, out_off: u32, norm: u32, n: u32, t: u32, stride: u32) {
        self.go(e, "k_dspark_rms", &DsparkRmsArgs { in_off, out_off, norm_off: norm, n, T: t, istride: stride, ostrate: stride, pad: 0, eps: self.eps }, (t as usize, 1, 1), 128);
    }

    // ------------------------------------------------------------------ injection

    /// Inject the taps of `n` positions (rows `row0..row0+n` of the engine taps buffer, laid out
    /// [4][taps_rows][DE]) into the draft K/V caches at positions `p0..p0+n`; also refreshes the
    /// f_rnn ring. The target's taps must have been captured (engine `taps` set) for those positions.
    pub fn inject(&self, p0: usize, n: usize, row0: usize) {
        assert!(n <= INJ, "inject chunk too large: {n}");
        assert!(p0 + n <= self.max_ctx, "draft cache overflow");
        let taps = self.eng.taps.borrow().clone().expect("inject: engine taps not enabled");
        let tr = self.eng.taps_rows.get();
        let cb = self.eng.gpu.cmd();
        {
            let e = Enc::new(&cb);
            self.bind(&e, false);
            // taps (in the engine's buffer) -> arena taps_in [4][n][DE]
            for s in 0..4 {
                let c = crate::engine::DsparkCopyArgs { src_off: ((s * tr + row0) * DE) as u32, dst_off: self.ar.taps_in + (s * INJ * DE) as u32, n: DE as u32, T: n as u32, sstride: DE as u32, dstride: DE as u32 };
                e.buf(&taps, 0, 2);
                e.buf(&self.act, 0, 8);
                e.pso(&self.eng.gpu.pso("k_dspark_copy"));
                e.bytes(&c, 5);
                e.dispatch((n, 1, 1), 128);
                e.barrier();
            }
            e.buf(&self.act, 0, 2);
            // f_rnn (markov context) mix + ring store
            self.go(&e, "k_dspark_mix", &DsparkMixArgs { taps_off: self.ar.taps_in, out_off: self.ar.ix, mix_off: self.markov_ctx_mix, norm_off: self.markov_ctx_norm, T: n as u32, pad: 0, eps: self.eps }, (n, 1, 1), 128);
            self.go(&e, "k_dspark_ring", &DsparkRingArgs { src_off: self.ar.ix, ring_off: self.ar.ring, T: n as u32, P0: p0 as u32 }, (n, 1, 1), 128);
            // per layer: mix -> context K/V
            for l in 0..3 {
                let L = &self.layers[l];
                self.go(&e, "k_dspark_mix", &DsparkMixArgs { taps_off: self.ar.taps_in, out_off: self.ar.ix, mix_off: L.ctx_mix, norm_off: L.ctx_norm, T: n as u32, pad: 0, eps: self.eps }, (n, 1, 1), 128);
                self.dgemm(&e, &[Engine::gseg(&L.wkc, self.ar.ix, self.ar.kp)], n);
                self.dgemm(&e, &[Engine::gseg(&L.wvc, self.ar.ix, self.ar.vp)], n);
                let kvl = self.kv_layer[l] + self.lane.get() * self.lane_stride;
                self.go(&e, "k_dspark_kvstore", &DsparkKVStoreArgs { k_off: self.ar.kp, v_off: self.ar.vp, kvk_off: kvl as u32, kvv_off: (kvl + 2 * self.max_ctx * DHK * DHD) as u32, kc_norm_off: L.kc_norm, T: n as u32, P0: p0 as u32, pad: 0, eps: self.eps }, (n, DHK, 1), 128);
            }
            e.end();
        }
        cb.commit();
        cb.waitUntilCompleted();
    }

    // ------------------------------------------------------------------ block forward

    fn layer_fwd(&self, e: &Enc, l: usize, P: usize) {
        let L = &self.layers[l];
        let ar = self.ar;
        let es = DE as u32;
        // attention input norm
        self.rms(e, ar.x, ar.nx, L.attn_norm, es, DBLK as u32, es);
        // q / k / v projections (one batched GEMM)
        self.dgemm(e, &[Engine::gseg(&L.wq, ar.nx, ar.q), Engine::gseg(&L.wk, ar.nx, ar.k), Engine::gseg(&L.wv, ar.nx, ar.v)], DBLK);
        // per-head norms + rope
        self.rms(e, ar.q, ar.q, L.q_norm, DHD as u32, (DBLK * DH) as u32, DHD as u32);
        self.rms(e, ar.k, ar.k, L.k_norm, DHD as u32, (DBLK * DHK) as u32, DHD as u32);
        self.go(e, "k_dspark_rope", &DsparkRopeArgs { off: ar.q, T: DBLK as u32, heads: DH as u32, P0: P as u32 }, (DBLK, DH, 1), 64);
        self.go(e, "k_dspark_rope", &DsparkRopeArgs { off: ar.k, T: DBLK as u32, heads: DHK as u32, P0: P as u32 }, (DBLK, DHK, 1), 64);
        // transient block K/V (fp16) + non-causal attention over the injected context and the block
        self.go(e, "k_dspark_blockkv", &DsparkBlockKVArgs { k_off: ar.k, v_off: ar.v, kb_off: self.kv_blk_k as u32, vb_off: self.kv_blk_v as u32, k_norm_off: L.k_norm, T: DBLK as u32, P0: P as u32, pad: 0, eps: self.eps }, (DBLK, DHK, 1), 128);
        let committed = P;                      // positions 0..P-1 are in the cache
        let n_ctx = if L.swa { committed.min(DSWA) } else { committed };
        let start = committed - n_ctx;
        let kst = DHK * DHD * 2;                    // bytes per key row
        let kvl = self.kv_layer[l] + self.lane.get() * self.lane_stride;
        let kctx = kvl + start * kst;
        let vctx = kvl + 2 * self.max_ctx * DHK * DHD + start * kst;
        self.go(e, "k_dspark_attn", &DsparkAttnArgs { q_off: ar.q, out_off: ar.attn, kctx_off: kctx as u32, vctx_off: vctx as u32, kblk_off: self.kv_blk_k as u32, vblk_off: self.kv_blk_v as u32, n_ctx: n_ctx as u32, n_blk: DBLK as u32, kstride: (DHK * DHD) as u32, pad: 0 }, (DBLK, DH, 1), 32);
        // output projection + residual
        self.dgemm(e, &[Engine::gseg(&L.wo, ar.attn, ar.woh)], DBLK);
        self.go(e, "k_dspark_add", &DsparkAddArgs { x_off: ar.x, y_off: ar.woh, out_off: ar.x, n: (DBLK * DE) as u32 }, (DBLK * DE / 128, 1, 1), 128);
        // ffn
        self.rms(e, ar.x, ar.fin, L.ffn_norm, es, DBLK as u32, es);
        self.dgemm(e, &[Engine::gseg(&L.wgate, ar.fin, ar.g), Engine::gseg(&L.wup, ar.fin, ar.u)], DBLK);
        self.go(e, "k_dspark_silu", &DsparkSiluArgs { gate_off: ar.g, up_off: ar.u, out_off: ar.h, n: (DBLK * DFF) as u32 }, (DBLK * DFF / 128, 1, 1), 128);
        self.dgemm(e, &[Engine::gseg(&L.wdown, ar.h, ar.fout)], DBLK);
        self.go(e, "k_dspark_add", &DsparkAddArgs { x_off: ar.x, y_off: ar.fout, out_off: ar.x, n: (DBLK * DE) as u32 }, (DBLK * DE / 128, 1, 1), 128);
    }

    /// Propose `D` greedy tokens after the block anchored on `id_last` at position `P` (positions 0..P
    /// must already be injected). Returns the D proposal ids (read back after one GPU wait).
    pub fn propose(&self, P: usize, id_last: u32, D: usize) -> Vec<u32> {
        assert!(D >= 1 && D <= 7, "D in 1..=7");
        assert!(P + 1 + D <= self.max_ctx, "draft cache overflow");
        unsafe {
            let p = self.idx.contents().as_ptr() as *mut i32;
            *p = id_last as i32;
            let st = self.act.contents().as_ptr() as *mut f32;
            for i in 0..DRANK { *st.add(self.ar.state as usize + i) = 0.0; }
        }
        let cb = self.eng.gpu.cmd();
        {
            let e = Enc::new(&cb);
            self.bind(&e, false);
            // ---- block input: anchor = target embedding of id_last (token-normed), rows 1..7 = mask columns
            let ea = EmbedArgs { emb_lo: self.eng.tok_embd.off as u32, emb_hi: (self.eng.tok_embd.off >> 32) as u32, row_bytes: self.eng.tok_embd.row_bytes,
                                 norm_off: self.token_embd_norm, out0: self.ar.x, out1: self.ar.x, tok_index: 0, eps: self.eps };
            e.buf(&self.eng.w, 0, 0);
            self.go(&e, "k_embed", &ea, (1, 1, 1), 256);
            e.buf(&self.w, 0, 0);
            self.go(&e, "k_dspark_mask", &DsparkMaskArgs { mask_off: self.mask_embd, out_off: self.ar.x }, (DBLK, 1, 1), 128);
            // ---- 3 layers
            for l in 0..3 { self.layer_fwd(&e, l, P); }
            // ---- final norm -> hidden rows
            self.rms(&e, self.ar.x, self.ar.hidden, self.output_norm, DE as u32, DBLK as u32, DE as u32);
            // ---- base logits: the target's output matrix over all 8 hidden rows (Q6_K in the target's W)
            e.buf(&self.eng.w, 0, 0);
            let mut segs = Vec::with_capacity(DBLK);
            for i in 0..DBLK { segs.push(Engine::seg(&self.eng.output, self.ar.hidden + (i as u32 * DE as u32), self.ar.base + (i as u32 * VPAD as u32))); }
            self.dmv(&e, &segs);
            e.buf(&self.w, 0, 0);
            // ---- markov chain: one link per proposal
            let ctx = self.ar.ring + (((P + RING - 1) % RING) as u32 * DE as u32);   // f_rnn of position P-1
            for j in 1..=D {
                // bisection: INK_NO_MARKOV takes the raw target-LM-head prediction on the block row,
                // skipping the markov bias entirely (is the block->LM path alone correct?)
                if std::env::var("INK_NO_MARKOV").is_err() {
                    self.go(&e, "k_dspark_gather", &DsparkGatherArgs { w_off: self.markov_w1.off as u32, idx_slot: (j - 1) as u32, out_off: self.ar.w1, n: DRANK as u32 }, (1, 1, 1), 128);
                    self.go(&e, "k_dspark_joint", &DsparkJointArgs { state_off: self.ar.state, w1_off: self.ar.w1, hidden_off: self.ar.hidden + (j as u32 * DE as u32), ctx_off: ctx, out_off: self.ar.joint }, (5, 1, 1), 1024);
                    self.dmv(&e, &[Engine::seg_pb(self.joint_proj.off as u32, (3 * DRANK) as u32, (2 * DRANK + 2 * DE) as u32, self.ar.joint, self.ar.jout)]);
                    self.go(&e, "k_dspark_rnn", &DsparkRnnArgs { j_off: self.ar.jout, state_off: self.ar.state, markov_off: self.ar.markov }, (1, 1, 1), 256);
                    self.dmv(&e, &[Engine::seg_pb(self.markov_w2.off as u32, DVOCAB as u32, DRANK as u32, self.ar.markov, self.ar.bias)]);
                    self.go(&e, "k_dspark_addcap", &DsparkAddCapArgs { base_off: self.ar.base + (j as u32 * VPAD as u32), bias_off: self.ar.bias, n: VPAD as u32, pad: 0, softcap: self.softcap }, (VPAD / 128, 1, 1), 128);
                }
                self.argmax(&e, self.ar.base + (j as u32 * VPAD as u32), j as u32);
            }
            e.end();
        }
        cb.commit();
        cb.waitUntilCompleted();
        if std::env::var("INK_SPEC_DEBUG").is_ok() {
            unsafe {
                let a = self.act.contents().as_ptr() as *const f32;
                let stats = |base: u32, n: usize, tag: &str| {
                    let v = std::slice::from_raw_parts(a.add(base as usize), n);
                    let (mut mn, mut mx, mut s) = (f32::MAX, f32::MIN, 0.0f64);
                    let mut nan = 0;
                    for &x in v { if x.is_nan() { nan += 1; } else { mn = mn.min(x); mx = mx.max(x); s += x as f64; } }
                    eprintln!("[spec] {tag}: n={n} nan={nan} min={mn:.3} max={mx:.3} mean={:.3} head={:?}", s / v.len() as f64, &v[..4.min(n)]);
                };
                stats(self.ar.base + 1 * VPAD as u32, 64, "base row1[0..64]");
                stats(self.ar.base + 1 * VPAD as u32, 201024, "base row1");
                stats(self.ar.bias, 201024, "bias link1");
                stats(self.ar.hidden, 2304, "hidden row1");
                stats(self.ar.joint, 5120, "joint link1");
                let j = std::slice::from_raw_parts(a.add(self.ar.joint as usize), 5120);
                let nanregions: Vec<usize> = (0..5120).filter(|&i| j[i].is_nan()).collect();
                if !nanregions.is_empty() { eprintln!("[spec] joint nan region: {}..={} ({}), sample [0..8]={:?} [250..264]={:?} [510..524]={:?} [2810..2824]={:?}", nanregions[0], nanregions[nanregions.len()-1], nanregions.len(), &j[..8], &j[250..264], &j[510..524], &j[2810..2824]); }
                stats(self.ar.state, 256, "state");
                stats(self.ar.w1, 256, "w1");
                let ring = std::slice::from_raw_parts(a.add((self.ar.ring + (((P + RING - 1) % RING) as u32 * DE as u32)) as usize), 8);
                eprintln!("[spec] ctx(ring) first8: {:?}", ring);
            }
        }
        unsafe {
            let p = self.idx.contents().as_ptr() as *const i32;
            (1..=D).map(|j| *p.add(j) as u32).collect()
        }
    }
}

// ----------------------------------------------------------------------------- the spec loop

/// Single-stream greedy speculative decoding: draft K tokens with the DSpark drafter, verify them
/// against the target in one batched prefill, keep the accepted prefix. Greedy output is identical
/// to the non-speculative path whenever the draft is consistent (ties break the same way).
pub struct Spec<'a> {
    pub eng: &'a Engine,
    pub d: Draft<'a>,
    pub lane: usize,
    /// committed positions 0..n_past (the last one is the anchor id_last)
    pub n_past: usize,
    pub gen: usize,
    pub n_draft: usize,          // draft tokens proposed
    pub n_acc: usize,            // draft tokens accepted
    pub n_tok: usize,            // draft tokens compared (per-token metric, any position)
    pub n_tok_match: usize,      // draft tokens that matched the target (per-token metric, like the training eval)
    pub n_rounds: usize,         // verify rounds
    pub draft_time: Duration,
    pub verify_time: Duration,
    pub gen_time: Duration,
}

impl<'a> Spec<'a> {
    pub fn new(eng: &'a Engine, d: Draft<'a>) -> Spec<'a> {
        let lane = eng.lane();
        // the taps buffer: [4 slots][64 rows][DE] f32 (the slot stride is fixed at 64 for every capture)
        let taps = eng.gpu.buffer(4 * 64 * DE * 4);
        *eng.taps.borrow_mut() = Some(taps);
        eng.taps_rows.set(64);
        let vlog = eng.gpu.buffer((8 * VPAD + 8 * DE + 512) * 4);
        *eng.vlog.borrow_mut() = Some(vlog);
        Spec { eng, d, lane, n_past: 0, gen: 0, n_draft: 0, n_acc: 0, n_tok: 0, n_tok_match: 0, n_rounds: 0, draft_time: Duration::ZERO, verify_time: Duration::ZERO, gen_time: Duration::ZERO }
    }

    fn lane_select(&self) { self.eng.select_lane(self.lane); }

    /// Prefill the prompt with tap capture, injecting every position into the draft cache.
    pub fn prefill_prompt(&mut self, toks: &[u32]) {
        self.lane_select();
        self.eng.set_tokens(0, toks);
        self.eng.reserve(toks.len() + 1, true);
        self.eng.ensure_batch(PCHUNK);
        let saved_tail = self.eng.tail.get();
        self.eng.tail.set(false);       // the last layer must compute every row for the taps
        let mut p0 = 0usize;
        while p0 < toks.len() {
            let t = (toks.len() - p0).min(PCHUNK);
            // the last chunk also computes the argmax of the final prompt position: the first generated
            // token is read from it directly (re-stepping that position would double-apply its conv tap).
            let last = p0 + t == toks.len();
            let cb = self.eng.gpu.cmd();
            self.eng.encode_prefill(&cb, p0, t, last, last);
            cb.commit();
            cb.waitUntilCompleted();
            self.d.inject(p0, t, 0);
            p0 += t;
        }
        self.eng.tail.set(saved_tail);
        self.n_past = toks.len();
    }

    /// Decode one token at the current position (first token, or a fallback when the draft can't run),
    /// capturing its taps and injecting it. NOTE: the next token is the true greedy argmax of the
    /// LAST committed position (n_past-1) at its real position — do NOT re-place that token at n_past,
    /// which shifts the position and diverges from the non-speculative path.
    pub fn decode_one(&mut self) -> u32 {
        self.lane_select();
        let p = self.n_past;                       // first free position (the token we generate)
        if p == 0 { return self.eng.token_at(0); }
        // token_at(p) is the greedy argmax of position p-1, already computed by whatever committed p-1
        // (prefill_prompt's last chunk, or the previous round's verify). Do NOT re-step p-1: its conv
        // state is already in the cache, and re-running the position double-applies the conv tap.
        let x = self.eng.token_at(p);
        let dbg = std::env::var("INK_SPEC_TOKS").is_ok();
        if dbg { eprintln!("[decode_one] p={p} lane={} x={x}", self.eng.lane()); }
        // commit x at position p (process it so its KV/conv state exists), then it anchors the draft.
        // argmax=true leaves the argmax of position p (predicting p+1) for the next op to read.
        self.eng.set_tokens(p, &[x]);
        self.eng.gen_reserve(p);
        self.eng.step(p, true, true).waitUntilCompleted();
        self.n_past = p + 1;
        self.d.inject(p, 1, 0);
        x
    }

    /// One spec round: propose D at the next free position `pos0` (the anchor id_last is re-placed there,
    /// exactly as llama.cpp's server does), verify in one target prefill, accept the prefix.
    /// Returns the accepted draft tokens and the target's pick (replacement or bonus).
    pub fn round(&mut self) -> (Vec<u32>, u32) {
        let pos0 = self.n_past;              // the next free position; the anchor sits at pos0-1
        let id_last = self.eng.token_at(pos0 - 1);
        // invariant: token_at(pos0) is the target's greedy pick for position pos0, computed when pos0-1 was
        // committed. Validating ds[0] against it is why the anchor must NOT be re-processed in the verify.
        let anchor_pred = self.eng.token_at(pos0);
        let room = self.eng.max_ctx.saturating_sub(self.n_past + 2);
        let d_override = std::env::var("INK_SPEC_D").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(7);
        let D = 7.min(room).min(d_override);
        if D < 1 { return (Vec::new(), self.decode_one()); }
        // ---- propose
        let t0 = Instant::now();
        let ds = self.d.propose(pos0, id_last, D);
        self.draft_time += t0.elapsed();
        self.n_draft += D;
        // ---- verify: batch the D draft tokens at pos0..pos0+D-1. The anchor at pos0-1 is already in the K/V
        //      and conv state; re-including it would double-apply its conv tap (measured: corrupts row 0).
        //      verify row i (draft ds[i] at pos0+i) writes the argmax of position pos0+i to toks[pos0+i+1].
        self.lane_select();
        let cs_snap = self.eng.save_cs();
        self.eng.set_tokens(pos0, &ds);
        self.eng.reserve(pos0 + D + 2, true);
        self.eng.ensure_batch(D);
        let t0 = Instant::now();
        let cb = self.eng.gpu.cmd();
        self.eng.encode_prefill_verify(&cb, pos0, D);
        cb.commit();
        cb.waitUntilCompleted();
        self.verify_time += t0.elapsed();
        // ---- accept the longest matching prefix:
        //   ds[0] (for pos0)   vs anchor_pred (argmax of pos0-1, already known)
        //   ds[i] (for pos0+i) vs verify row i-1's argmax = toks[pos0+i]   (i >= 1)
        let mut k = 0usize;
        if D > 0 && ds[0] == anchor_pred && ds[0] != EOS {
            k = 1;
            while k < D { let pred = self.eng.token_at(pos0 + k); if ds[k] == pred && ds[k] != EOS { k += 1; } else { break; } }
        }
        let new_last = if k == 0 { anchor_pred } else { self.eng.token_at(pos0 + k) };
        // per-token metric (like the training eval): every draft token vs the target's pick at its position,
        // independent of the accepted prefix. Compare against the teacher-forced corpus acceptance.
        for j in 0..D {
            let tgt = if j == 0 { anchor_pred } else { self.eng.token_at(pos0 + j) };
            if ds[j] == tgt { self.n_tok_match += 1; }
            self.n_tok += 1;
        }
        if std::env::var("INK_SPEC_DEBUG").is_ok() {
            let preds: Vec<u32> = (0..=D).map(|i| if i == 0 { anchor_pred } else { self.eng.token_at(pos0 + i) }).collect();
            eprintln!("[spec] round pos0={pos0} id_last={id_last} ds={ds:?} preds={preds:?} k={k} new_last={new_last}");
        }
        // ---- commit the accepted prefix (ds[..k]) + the target's pick with DECODE steps: the parity baseline is a pure
        // decode loop, and a batched prefill's fp16 rounding differs enough (~0.1 rmse) to flip an occasional
        // near-tie over a long run. Decode steps keep the committed state bit-for-bit on the baseline trajectory;
        // each step also captures the DSpark taps, so the draft cache is populated correctly.
        self.eng.load_cs(&cs_snap);
        let mut commit = ds[..k].to_vec();
        commit.push(new_last);
        let lastj = commit.len() - 1;
        for (j, &tok) in commit.iter().enumerate() {
            let p = pos0 + j;
            self.eng.set_tokens(p, &[tok]);
            self.eng.gen_reserve(p);
            self.eng.step(p, true, j == lastj).waitUntilCompleted();   // logits for the slot-3 tap
            self.d.inject(p, 1, 0);
        }
        self.n_past = pos0 + k + 1;
        self.n_acc += k;
        self.n_rounds += 1;
        (ds[..k].to_vec(), new_last)
    }

    /// Generate `max` tokens after `prefill_prompt`, returning the emitted ids. Greedy.
    pub fn generate(&mut self, max: usize) -> Vec<u32> {
        let mut out = Vec::new();
        let t0 = Instant::now();
        // the first token must come from the target (the draft needs an anchor)
        let first = self.decode_one();
        out.push(first);
        while out.len() < max {
            if self.n_past + 2 >= self.eng.max_ctx { break; }
            let (acc, last) = self.round();
            out.extend(acc);
            out.push(last);
        }
        self.gen = out.len();
        self.gen_time = t0.elapsed();
        out
    }
}
