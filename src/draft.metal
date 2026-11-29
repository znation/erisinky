// DSpark (Inkling 2 Mini) block drafter kernels.
//
// The drafter is a 3-layer transformer (hidden 2304, 24 q-heads / 8 kv-heads, head 128,
// ffn 9216, Q8_0 weights) that reads four tap rows of the target model's hidden states
// (visits 5/23/41 + the normalised final row), runs a non-causal 8-row block
// [anchor, mask x 7], and predicts the next tokens with a small recurrent Markov head.
// See the llama.cpp PR #32218 (dflash/dspark) for the reference semantics.

#include <metal_stdlib>
using namespace metal;

constant uint DE    = 2304;   // hidden width
constant uint DH    = 24;     // q heads
constant uint DHK   = 8;      // kv heads
constant uint DHD   = 128;    // head dim
constant uint DFF   = 9216;   // ffn width
constant uint DBLK  = 8;      // block size (anchor + 7 masks)
constant uint DRANK = 256;    // markov recurrent rank
constant uint DVOCAB = 200058; // tokenizer ids (draft vocab)
constant uint VPAD  = 201024;  // padded target vocab rows (lm head)

// -------------------------------------------------------------------------- generic

// copy T rows of n floats: src = A[src_off + t*sstride], dst = BUF8[dst_off + t*dstride]
struct DsparkCopyArgs { uint src_off, dst_off, n, T, sstride, dstride; };
kernel void k_dspark_copy(device float * A [[buffer(2)]], device float * B8 [[buffer(8)]],
                          constant DsparkCopyArgs & a [[buffer(5)]],
                          uint t [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    if (t >= a.T) return;
    device const float * s = A + a.src_off + t * a.sstride;
    device float * d = B8 + a.dst_off + t * a.dstride;
    for (uint i = tid; i < a.n; i += 128) d[i] = s[i];
}

// elementwise add: out[i] = x[i] + y[i]  (out may alias x)
struct DsparkAddArgs { uint x_off, y_off, out_off, n; };
kernel void k_dspark_add(device float * A [[buffer(2)]], constant DsparkAddArgs & a [[buffer(5)]],
                         uint tid [[thread_index_in_threadgroup]]) {
    for (uint i = tid; i < a.n; i += 128) A[a.out_off + i] = A[a.x_off + i] + A[a.y_off + i];
}

// -------------------------------------------------------------------------- rms norm

// row t at in_off + t*istride: out[i] = x[i] * w[i] * rsqrt(mean(x^2) + eps)
struct DsparkRmsArgs { uint in_off, out_off, norm_off, n, T, istride, ostrate, pad; float eps; };
kernel void k_dspark_rms(device const uchar * PB [[buffer(1)]], device float * A [[buffer(2)]],
                         constant DsparkRmsArgs & a [[buffer(5)]],
                         uint t [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                         ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float sh[4];
    if (t >= a.T) return;
    device const float * x = A + a.in_off + t * a.istride;
    device const float * w = (device const float *) (PB + a.norm_off);
    float ss = 0.0f;
    for (uint i = tid; i < a.n; i += 128) ss += x[i] * x[i];
    const float s = simd_sum(ss);
    if (lane == 0) sh[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = rsqrt((sh[0] + sh[1] + sh[2] + sh[3]) / float(a.n) + a.eps);
    device float * o = A + a.out_off + t * a.ostrate;
    for (uint i = tid; i < a.n; i += 128) o[i] = x[i] * w[i] * inv;
}

// -------------------------------------------------------------------------- rope

// in-place RoPE over the trailing DHD dims of each head row: [T][heads][DHD]
struct DsparkRopeArgs { uint off, T, heads, P0; };
kernel void k_dspark_rope(device float * A [[buffer(2)]], constant DsparkRopeArgs & a [[buffer(5)]],
                          uint2 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    const uint t = tg.x, h = tg.y;
    if (t >= a.T || h >= a.heads) return;
    const float pos = float(a.P0 + t);
    device float * row = A + a.off + (t * a.heads + h) * DHD;
    for (uint d = tid; d < DHD / 2; d += 128) {
        const float f = pos * pow(1e6f, -2.0f * float(d) / float(DHD));
        const float c = cos(f), s = sin(f);
        const float x0 = row[2 * d], x1 = row[2 * d + 1];
        row[2 * d] = x0 * c - x1 * s;
        row[2 * d + 1] = x0 * s + x1 * c;
    }
}

// -------------------------------------------------------------------------- attention

// non-causal GQA over injected context + the block rows, one threadgroup per (row, q-head):
// 32 threads (one simdgroup), thread d handles dims d, d+32, d+64, d+96; online softmax in registers.
struct DsparkAttnArgs {
    uint q_off, out_off, kctx_off, vctx_off, kblk_off, vblk_off;
    uint n_ctx, n_blk, kstride, pad;
};
kernel void k_dspark_attn(device half * KV [[buffer(3)]], device float * A [[buffer(2)]],
                          constant DsparkAttnArgs & a [[buffer(5)]],
                          uint2 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    const uint row = tg.x, head = tg.y;
    if (row >= DBLK || head >= DH) return;
    const uint kvh = head / (DH / DHK);            // 3 q-heads share one kv-head
    device const float * q = A + a.q_off + (row * DH + head) * DHD;
    device float * o = A + a.out_off + (row * DH + head) * DHD;
    const uint kst = a.kstride;                    // halves per key row (DHK * DHD)
    device const half * kc = (device const half *) ((device const uchar *) KV + a.kctx_off);
    device const half * vc = (device const half *) ((device const uchar *) KV + a.vctx_off);
    device const half * kb = (device const half *) ((device const uchar *) KV + a.kblk_off);
    device const half * vb = (device const half *) ((device const uchar *) KV + a.vblk_off);
    const uint d0 = lane, d1 = lane + 32, d2 = lane + 64, d3 = lane + 96;
    const float kqs = 0.08838834764831845f;        // 1/sqrt(128)
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float m = -INFINITY, l = 0.0f;
    const uint N = a.n_ctx + a.n_blk;
    for (uint k = 0; k < N; k++) {
        device const half * kr;
        device const half * vr;
        if (k < a.n_ctx) { kr = kc + k * kst + kvh * DHD; vr = vc + k * kst + kvh * DHD; }
        else { const uint b = k - a.n_ctx; kr = kb + b * kst + kvh * DHD; vr = vb + b * kst + kvh * DHD; }
        const float s = simd_sum(q[d0] * float(kr[d0]) + q[d1] * float(kr[d1]) + q[d2] * float(kr[d2]) + q[d3] * float(kr[d3])) * kqs;
        const float m2 = fmax(m, s);
        const float alpha = exp(m - m2), beta = exp(s - m2);
        acc0 = acc0 * alpha + beta * float(vr[d0]);
        acc1 = acc1 * alpha + beta * float(vr[d1]);
        acc2 = acc2 * alpha + beta * float(vr[d2]);
        acc3 = acc3 * alpha + beta * float(vr[d3]);
        l = l * alpha + beta;
        m = m2;
    }
    o[d0] = acc0 / l;
    o[d1] = acc1 / l;
    o[d2] = acc2 / l;
    o[d3] = acc3 / l;
}

// -------------------------------------------------------------------------- injection

// per position: y = rms_norm( sum_j softmax(mix)[j] * taps[j] )   (taps [4][T][DE] f32)
struct DsparkMixArgs { uint taps_off, out_off, mix_off, norm_off, T, pad; float eps; };
kernel void k_dspark_mix(device const uchar * PB [[buffer(1)]], device float * A [[buffer(2)]],
                         constant DsparkMixArgs & a [[buffer(5)]],
                         uint t [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                         ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float sh[4];
    if (t >= a.T) return;
    device const float * mw = (device const float *) (PB + a.mix_off);
    const float mx = fmax(fmax(mw[0], mw[1]), fmax(mw[2], mw[3]));
    const float e0 = exp(mw[0] - mx), e1 = exp(mw[1] - mx), e2 = exp(mw[2] - mx), e3 = exp(mw[3] - mx);
    const float inv = 1.0f / (e0 + e1 + e2 + e3);
    device const float * t0 = A + a.taps_off + 0 * a.T * DE + t * DE;
    device const float * t1 = A + a.taps_off + 1 * a.T * DE + t * DE;
    device const float * t2 = A + a.taps_off + 2 * a.T * DE + t * DE;
    device const float * t3 = A + a.taps_off + 3 * a.T * DE + t * DE;
    device const float * w = (device const float *) (PB + a.norm_off);
    float ss = 0.0f;
    for (uint i = tid; i < DE; i += 128) {
        const float v = (e0 * t0[i] + e1 * t1[i] + e2 * t2[i] + e3 * t3[i]) * inv;
        ss += v * v;
    }
    const float s = simd_sum(ss);
    if (lane == 0) sh[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float invr = rsqrt((sh[0] + sh[1] + sh[2] + sh[3]) / float(DE) + a.eps);
    device float * o = A + a.out_off + t * DE;
    for (uint i = tid; i < DE; i += 128) {
        const float v = (e0 * t0[i] + e1 * t1[i] + e2 * t2[i] + e3 * t3[i]) * inv;
        o[i] = v * w[i] * invr;
    }
}

// store injected K/V: rms(K row, kc_norm), rope, fp16 store into the cache; V fp16 as is
struct DsparkKVStoreArgs { uint k_off, v_off, kvk_off, kvv_off, kc_norm_off, T, P0, pad; float eps; };
kernel void k_dspark_kvstore(device half * KV [[buffer(3)]], device const uchar * PB [[buffer(1)]], device float * A [[buffer(2)]],
                             constant DsparkKVStoreArgs & a [[buffer(5)]],
                             uint2 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                             ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float sh[4];
    const uint t = tg.x, h = tg.y;
    if (t >= a.T || h >= DHK) return;
    const uint pos = a.P0 + t;
    device const float * krow = A + a.k_off + (t * DHK + h) * DHD;
    device const float * vrow = A + a.v_off + (t * DHK + h) * DHD;
    device const float * w = (device const float *) (PB + a.kc_norm_off);
    float ss = 0.0f;
    for (uint i = tid; i < DHD; i += 128) ss += krow[i] * krow[i];
    const float s = simd_sum(ss);
    if (lane == 0) sh[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = rsqrt((sh[0] + sh[1] + sh[2] + sh[3]) / float(DHD) + a.eps);
    device half * ko = (device half *) ((device uchar *) KV + a.kvk_off) + (pos * DHK + h) * DHD;
    device half * vo = (device half *) ((device uchar *) KV + a.kvv_off) + (pos * DHK + h) * DHD;
    for (uint i = tid; i < DHD; i += 128) {
        const uint d2 = i / 2, odd = i & 1;
        const float f = float(pos) * pow(1e6f, -2.0f * float(d2) / float(DHD));
        const float c = cos(f), sn = sin(f);
        const float x0 = krow[2 * d2] * w[2 * d2] * inv, x1 = krow[2 * d2 + 1] * w[2 * d2 + 1] * inv;
        ko[i] = half(odd ? x0 * sn + x1 * c : x0 * c - x1 * sn);
        vo[i] = half(vrow[i]);
    }
}

// block rows' K/V (transient): rms(K, k_norm), rope, fp16 into blk buffers; V fp16 as is
struct DsparkBlockKVArgs { uint k_off, v_off, kb_off, vb_off, k_norm_off, T, P0, pad; float eps; };
kernel void k_dspark_blockkv(device half * KV [[buffer(3)]], device const uchar * PB [[buffer(1)]], device float * A [[buffer(2)]],
                             constant DsparkBlockKVArgs & a [[buffer(5)]],
                             uint2 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                             ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float sh[4];
    const uint t = tg.x, h = tg.y;
    if (t >= a.T || h >= DHK) return;
    const uint pos = a.P0 + t;
    device const float * krow = A + a.k_off + (t * DHK + h) * DHD;
    device const float * vrow = A + a.v_off + (t * DHK + h) * DHD;
    device const float * w = (device const float *) (PB + a.k_norm_off);
    float ss = 0.0f;
    for (uint i = tid; i < DHD; i += 128) ss += krow[i] * krow[i];
    const float s = simd_sum(ss);
    if (lane == 0) sh[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = rsqrt((sh[0] + sh[1] + sh[2] + sh[3]) / float(DHD) + a.eps);
    device half * ko = (device half *) ((device uchar *) KV + a.kb_off) + (t * DHK + h) * DHD;
    device half * vo = (device half *) ((device uchar *) KV + a.vb_off) + (t * DHK + h) * DHD;
    for (uint i = tid; i < DHD; i += 128) {
        const uint d2 = i / 2, odd = i & 1;
        const float f = float(pos) * pow(1e6f, -2.0f * float(d2) / float(DHD));
        const float c = cos(f), sn = sin(f);
        const float x0 = krow[2 * d2] * w[2 * d2] * inv, x1 = krow[2 * d2 + 1] * w[2 * d2 + 1] * inv;
        ko[i] = half(odd ? x0 * sn + x1 * c : x0 * c - x1 * sn);
        vo[i] = half(vrow[i]);
    }
}

// -------------------------------------------------------------------------- block

// mask rows: row t (1..7) = mask_embd column t-1
struct DsparkMaskArgs { uint mask_off, out_off; };
kernel void k_dspark_mask(device const uchar * PB [[buffer(1)]], device float * A [[buffer(2)]],
                          constant DsparkMaskArgs & a [[buffer(5)]],
                          uint t [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    if (t == 0 || t >= DBLK) return;
    device const float * m = (device const float *) (PB + a.mask_off) + (t - 1) * DE;
    device float * o = A + a.out_off + t * DE;
    for (uint i = tid; i < DE; i += 128) o[i] = m[i];
}

// silu(gate) * up
struct DsparkSiluArgs { uint gate_off, up_off, out_off, n; };
kernel void k_dspark_silu(device float * A [[buffer(2)]], constant DsparkSiluArgs & a [[buffer(5)]],
                          uint tid [[thread_index_in_threadgroup]]) {
    for (uint i = tid; i < a.n; i += 128) {
        const float g = A[a.gate_off + i];
        A[a.out_off + i] = (g / (1.0f + exp(-g))) * A[a.up_off + i];
    }
}

// -------------------------------------------------------------------------- markov head

// w1 row gather: out[d] = bf16(PB[w_off + IDX[idx_slot]*n*2 + d*2])
struct DsparkGatherArgs { uint w_off, idx_slot, out_off, n; };
kernel void k_dspark_gather(device const uchar * PB [[buffer(1)]], device float * A [[buffer(2)]],
                            device const int * IDX [[buffer(6)]], constant DsparkGatherArgs & a [[buffer(5)]],
                            uint tid [[thread_index_in_threadgroup]]) {
    const int idx = IDX[a.idx_slot];
    device const ushort * w = (device const ushort *) (PB + a.w_off) + (ulong) idx * a.n;
    for (uint i = tid; i < a.n; i += 128) A[a.out_off + i] = as_type<float>(uint(ushort(w[i])) << 16);
}

// joint = [state | w1 | hidden | f_rnn], 5120 floats
struct DsparkJointArgs { uint state_off, w1_off, hidden_off, ctx_off, out_off; };
kernel void k_dspark_joint(device float * A [[buffer(2)]], constant DsparkJointArgs & a [[buffer(5)]],
                           uint tid [[thread_index_in_threadgroup]]) {
    if (tid < DRANK) A[a.out_off + tid] = A[a.state_off + tid];
    else if (tid < 2 * DRANK) A[a.out_off + tid] = A[a.w1_off + tid - DRANK];
    else if (tid < 2 * DRANK + DE) A[a.out_off + tid] = A[a.hidden_off + tid - 2 * DRANK];
    else A[a.out_off + tid] = A[a.ctx_off + tid - 2 * DRANK - DE];
}

// gated rnn step + latent
struct DsparkRnnArgs { uint j_off, state_off, markov_off; };
kernel void k_dspark_rnn(device float * A [[buffer(2)]], constant DsparkRnnArgs & a [[buffer(5)]],
                         uint tid [[thread_index_in_threadgroup]]) {
    if (tid >= DRANK) return;
    const float g = 1.0f / (1.0f + exp(-A[a.j_off + tid]));
    const float c = tanh(A[a.j_off + DRANK + tid]);
    const float st = A[a.state_off + tid];
    A[a.state_off + tid] = c + g * (st - c);
    A[a.markov_off + tid] = tanh(A[a.j_off + 2 * DRANK + tid]);
}

// col = softcap * tanh((base + bias)/softcap); bias has DVOCAB entries, base VPAD
struct DsparkAddCapArgs { uint base_off, bias_off, n, pad; float softcap; };
kernel void k_dspark_addcap(device float * A [[buffer(2)]], constant DsparkAddCapArgs & a [[buffer(5)]],
                            uint tid [[thread_index_in_threadgroup]]) {
    for (uint i = tid; i < a.n; i += 128) {
        const float b = (i < DVOCAB) ? A[a.bias_off + i] : 0.0f;
        const float v = A[a.base_off + i] + b;
        A[a.base_off + i] = a.softcap * tanh(v / a.softcap);
    }
}

// f_rnn ring store: slot (P0+t) % 9
struct DsparkRingArgs { uint src_off, ring_off, T, P0; };
kernel void k_dspark_ring(device float * A [[buffer(2)]], constant DsparkRingArgs & a [[buffer(5)]],
                          uint t [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    if (t >= a.T) return;
    device float * d = A + a.ring_off + ((a.P0 + t) % 9) * DE;
    device const float * s = A + a.src_off + t * DE;
    for (uint i = tid; i < DE; i += 128) d[i] = s[i];
}
