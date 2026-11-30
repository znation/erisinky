#!/usr/bin/env python3
"""Emit a llama-quantize --tensor-type-file from an existing GGUF.

The type file mirrors every tensor of MODEL exactly (so dense/norm types are
preserved), with optional overrides: --set SUBSTRING=TYPE replaces the type of
every tensor whose name contains SUBSTRING.

  tools/gguf_tensor_types.py base.gguf --set ffn_gate_up_exps=q2_0 > types.txt
"""
import argparse
import struct
import sys

# ggml type ids -> llama-quantize type names (subset used by Inkling 2 Mini)
NAMES = {
    0: "f32", 1: "f16", 2: "q4_0", 3: "q4_1", 6: "q5_0", 7: "q5_1", 8: "q8_0",
    9: "q8_1", 10: "q2_k", 11: "q3_k", 12: "q4_k", 13: "q5_k", 14: "q6_k",
    15: "q8_k", 30: "bf16", 42: "q2_0",
}

SCALAR = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}


def read(f, fmt):
    return struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))[0]


def read_str(f):
    return f.read(read(f, "Q")).decode("utf-8", "replace")


def skip_value(f, t):
    if t in SCALAR:
        f.seek(struct.calcsize("<" + SCALAR[t]), 1)
    elif t == 8:
        f.seek(read(f, "Q"), 1)
    elif t == 9:
        et, n = read(f, "I"), read(f, "Q")
        if et in SCALAR:
            f.seek(struct.calcsize("<" + SCALAR[et]) * n, 1)
        else:
            for _ in range(n):
                skip_value(f, et)
    else:
        raise ValueError(f"unknown gguf value type {t}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model")
    ap.add_argument("--set", action="append", default=[], metavar="SUBSTRING=TYPE",
                    help="override every tensor whose name contains SUBSTRING")
    args = ap.parse_args()
    overrides = []
    for s in args.set:
        sub, _, ty = s.partition("=")
        if not sub or not ty:
            ap.error(f"--set wants SUBSTRING=TYPE, got {s!r}")
        overrides.append((sub, ty.lower()))

    with open(args.model, "rb") as f:
        if f.read(4) != b"GGUF":
            sys.exit(f"{args.model}: not a GGUF file")
        read(f, "I")
        nt, nkv = read(f, "Q"), read(f, "Q")
        for _ in range(nkv):
            read_str(f)
            skip_value(f, read(f, "I"))
        for _ in range(nt):
            name = read_str(f)
            for _ in range(read(f, "I")):
                read(f, "Q")
            ty = read(f, "I")
            read(f, "Q")
            for sub, override in overrides:
                if sub in name:
                    ty = override
                    break
            if isinstance(ty, int):
                if ty not in NAMES:
                    sys.exit(f"{name}: unsupported ggml type {ty}")
                ty = NAMES[ty]
            print(f"{name}={ty}")


if __name__ == "__main__":
    try:
        main()
    except BrokenPipeError:      # e.g. piped into `head`
        sys.exit(0)
