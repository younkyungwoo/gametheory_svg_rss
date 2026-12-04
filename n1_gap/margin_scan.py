"""Margin-adjusted HJ values: solve the reach-avoid value with an effective Guard speed vG - dv, an effective
capture radius dc - ddc and (2v1) a Guard-Guard exclusion radius dc_gg, and evaluate the new value only at the
states we need (the 400 quad-transfer states and the 4000-5000 T0 analysis states) without keeping the grid.

    python margin_scan.py --k 1 --N 101 --dv -0.5,0,0.5 --ddc 0,0.1      # 1v1 scan (all combinations)
    python margin_scan.py --k 2 --dv 0 --ddc 0 --dc_gg 0.55               # 2v1 (N 41, Godunov, g 5)

Grid settings are the published ones: 1v1 LF, g_scale 16 (N 151, or N 101 for scans); 2v1 N 41 Godunov
g_scale 5. Each result is appended to out/margins/values_{1v1|2v1}.jsonl together with the query values.
The dv = ddc = 0 (and dc_gg = None) setting reproduces the published grids bit-for-bit (checked).
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import F1, OUT  # noqa: E402
from hj_solver import HJConfig, solve  # noqa: E402


def queries(k):
    tag = "1v1" if k == 1 else "2v1"
    z = np.load(os.path.join(F1, "out", f"samples_{tag}.npz"))
    return z["x0"].astype(np.float32)          # first 400 = quad-transfer states


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=1)
    ap.add_argument("--N", type=int, default=None)
    ap.add_argument("--dv", type=str, default="0")
    ap.add_argument("--ddc", type=str, default="0")
    ap.add_argument("--dc_gg", type=str, default="none")
    ap.add_argument("--save_fp16", type=str, default="", help="(2v1) also save the grid in fp16 to this .npy path")
    a = ap.parse_args()
    tag = "1v1" if a.k == 1 else "2v1"
    os.makedirs(os.path.join(OUT, "margins"), exist_ok=True)
    X = queries(a.k)
    if a.k == 1:
        base = dict(k_guards=1, N=a.N or 151, tol=3e-4, max_time=25.0, scheme="lf", g_scale=16.0)
    else:
        base = dict(k_guards=2, N=a.N or 41, tol=3e-4, max_time=14.0, scheme="godunov", g_scale=5.0)
    combos = itertools.product([float(x) for x in a.dv.split(",")], [float(x) for x in a.ddc.split(",")],
                               [None if x == "none" else float(x) for x in a.dc_gg.split(",")])
    for dv, ddc, dc_gg in combos:
        cfg = HJConfig(**base, dv=dv, ddc=ddc, dc_gg=dc_gg)
        t0 = time.time()
        if a.save_fp16:
            _, info = solve(cfg, a.save_fp16, verbose=False, query=X, return_array=False, out_dtype="float16")
        else:
            _, info = solve(cfg, None, verbose=False, query=X, return_array=False)
        q = np.asarray(info.pop("query_values"), np.float32)
        rec = dict(game=tag, N=cfg.N, dv=dv, ddc=ddc, dc_gg=dc_gg, scheme=cfg.scheme, g_scale=cfg.g_scale,
                   iterations=info["iterations"], horizon=info["horizon"], wall_s=time.time() - t0,
                   frac_V_le_0=float((q <= 0).mean()), values=q.tolist())
        print(json.dumps({k: v for k, v in rec.items() if k != "values"}), flush=True)
        with open(os.path.join(OUT, "margins", f"values_{tag}.jsonl"), "a") as f:
            f.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()
