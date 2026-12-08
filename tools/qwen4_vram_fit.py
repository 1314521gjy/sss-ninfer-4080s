#!/usr/bin/env python3
"""Qwen4 small-card VRAM fit planner (measured-based, 2026-12-08).

The numbers come from the S0 sweep on an RTX 4080 SUPER with whole-card
nvidia-smi, host experts, rk4v4, DFlash2, no vision and no prefix reuse.  The
total includes a ~1.15 GiB Windows desktop; `--reserve-mib` keeps room for a
different desktop/app load.

Examples:
  python tools/qwen4_vram_fit.py --vram 8 --ctx 32768
  python tools/qwen4_vram_fit.py --vram 12 --ctx 131072
"""

from __future__ import annotations

import argparse

# (ctx, chunk) -> whole-card MiB at expert-cache 0, measured.
BASE_MIB = {
    (8192, 128): 6082,   # 7106 at cache 1024
    (8192, 512): 7481,   # 7993 at cache 512
    (8192, 1024): 7551,
    (16384, 128): 6152,  # 7176 at cache 1024
    (16384, 512): 7547,
    (16384, 1024): 9208,
    (32768, 128): 6269,  # 7293 at cache 1024
    (32768, 512): 7661,  # 8173 at cache 512
    (32768, 1024): 9238,
}


def estimate(ctx: int, chunk: int, cache_mib: int) -> int | None:
    base = BASE_MIB.get((ctx, chunk))
    if base is None:
        return None
    return base + cache_mib


def plan(vram_gib: int, want_ctx: int, reserve_mib: int = 384,
         min_cache: int = 512, max_cache: int = 8192) -> dict:
    budget = vram_gib * 1024 - reserve_mib
    # 8 GB has only a measured point at 1024 MiB of cache; do not extrapolate
    # beyond it until a real 8 GB card confirms more headroom.
    cache_cap = 1024 if vram_gib <= 8 else max_cache
    best = None
    for ctx in (8192, 16384, 32768):
        if ctx > want_ctx:
            continue
        for chunk in (128, 512, 1024):
            base = BASE_MIB.get((ctx, chunk))
            if base is None or base > budget:
                continue
            # Largest cache that still fits, in 256 MiB steps.
            cache = min(cache_cap, (budget - base) // 256 * 256)
            if cache < min_cache:
                continue
            # Prefer more context, then more cache, then the larger chunk
            # (prefill speed) but keep 8 GB on chunk 128 when it matters.
            key = (ctx, cache, chunk)
            if best is None or key > best["key"]:
                best = {"key": key, "ctx": ctx, "chunk": chunk, "cache_mib": cache,
                        "estimate_mib": base + cache}
    if best is None:
        return {"fits": False, "vram_gib": vram_gib, "want_ctx": want_ctx,
                "reason": "no measured profile fits; need a smaller context or "
                          "the elastic KV/state work"}
    best.pop("key")
    best.update({
        "fits": True,
        "vram_gib": vram_gib,
        "want_ctx": want_ctx,
        "budget_mib": budget,
        "reserve_mib": reserve_mib,
        "args": [
            "--max-context", str(best["ctx"]),
            "--kv-capacity", str(best["ctx"]),
            "--max-concurrency", "1",
            "--kv-dtype", "rk4v4",
            "--gdn-state-fp16",
            "--prefill-cublas",
            "--prefill-chunk", str(best["chunk"]),
            "--expert-residency", "host",
            "--expert-cache-mib", str(best["cache_mib"]),
            "--expert-cpu-threads", "6",
            "--no-prefix-reuse",
            "--spec", "dflash2", "--draft-tokens", "7",
            "--draft-min-p", "0.7", "--lm-head-draft",
        ],
        "notes": "no --vision; the estimate includes a ~1.15 GiB desktop",
    })
    return best


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vram", type=int, required=True, help="card VRAM in GiB")
    ap.add_argument("--ctx", type=int, default=32768, help="wanted max context")
    ap.add_argument("--reserve-mib", type=int, default=384)
    args = ap.parse_args()
    p = plan(args.vram, args.ctx, args.reserve_mib)
    if not p["fits"]:
        print(f"NO FIT: {p['reason']}")
        return 1
    print(f"{args.vram} GB card, wanted ctx {args.ctx}:")
    print(f"  ctx={p['ctx']} chunk={p['chunk']} expert-cache={p['cache_mib']} MiB")
    print(f"  estimated whole card {p['estimate_mib']} MiB "
          f"(budget {p['budget_mib']} MiB, reserve {p['reserve_mib']})")
    print("  " + " ".join(p["args"]))
    print(f"  {p['notes']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
