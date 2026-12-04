"""Representative F1 matches on the MuJoCo quadrotor plant -> trajectory files, MP4 videos and a
self-contained HTML replay.

    python make_media.py            # both games; writes out/traj/f1_*_<case>.npz, out/videos/*.mp4,
                                    # out/f1_replay.html
Cases (picked from the T0 analysis samples, HJ minimax-lookahead play on both sides):
  straight : arrives-first state (Prop. 1), Striker flies straight in
  detour   : V <= 0 but no clear straight path (HJ adds this beyond the geometry)
  intercept: V > 0, Guard(s) interdict the Striker (1-for-1)
  block    : V > 0, Guard(s) hold the Striker off until T_max without contact
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)
os.environ.setdefault("MUJOCO_GL", "egl")


def pick_cases(tag, n_per=24):
    z = np.load(os.path.join(HERE, "out", f"samples_{tag}.npz"))
    v0, af, out, te = z["v0"], z["arrives_first"], z["outcome_lookahead"], z["tend_lookahead"]
    x0 = z["x0"]
    T = 20.0
    cases = {
        "straight": np.nonzero(af & (out == 1) & (v0 < -0.3) & (te > 0.8))[0],
        "detour": np.nonzero(~af & (v0 <= 0) & (out == 1) & (te > 1.0))[0],
        "intercept": np.nonzero((v0 > 0.3) & (out == -1) & (te < T - 0.1) & (te > 0.8))[0],
        "block": np.nonzero((v0 > 0.3) & (out == -1) & (te >= T - 0.1))[0],
    }
    return {k: x0[v[:n_per]] for k, v in cases.items()}, {k: v0[v[:n_per]] for k, v in cases.items()}


def main():
    from quad_transfer import make_policies, run_quad
    from svg.runner import save_traj, load_traj
    from svg.render import render_video, export_html
    os.makedirs(os.path.join(HERE, "out", "videos"), exist_ok=True)
    os.makedirs(os.path.join(HERE, "out", "traj"), exist_ok=True)
    episodes, summary = [], {}
    for k, tag in [(1, "1v1"), (2, "2v1")]:
        xs, vs = pick_cases(tag)
        hv1, hv2, la1, la2 = make_policies(k)
        names, X, V = [], [], []
        for case, arr in xs.items():
            for j in range(len(arr)):
                names.append(case); X.append(arr[j]); V.append(vs[case][j])
        if not X:
            continue
        X = np.stack(X)
        s_win, t_end, sims, cfg = run_quad(X, k, la1, la2, 20.0, record=range(len(X)), verbose=False)
        # keep, per case, the first quad run whose outcome matches the case
        want = {"straight": True, "detour": True, "intercept": False, "block": False}
        # per case, among quad runs whose outcome matches the case, the one with episode length closest
        # to a watchable target (s)
        target = {"straight": 1.2, "detour": 2.5, "intercept": 2.5, "block": 20.0}
        chosen, best = {}, {}
        for e, case in enumerate(names):
            ok = bool(s_win[e]) == want[case]
            if case == "block":
                ok = ok and t_end[e] >= 19.9
            if case == "intercept":
                ok = ok and t_end[e] < 19.9
            if ok and abs(t_end[e] - target[case]) < best.get(case, 1e9):
                chosen[case], best[case] = e, abs(t_end[e] - target[case])
        for case, e in chosen.items():
            tr = sims[e].trajectory()
            meta = dict(formulation="F1", game=tag, case=case, V0=float(V[e]), striker_win=bool(s_win[e]),
                        t_end=float(t_end[e]), x0=[float(v) for v in X[e]])
            p = os.path.join(HERE, "out", "traj", f"f1_{tag}_{case}.npz")
            save_traj(p, tr, cfg, meta)
            title = f"F1 {tag}: {case}  V(x0)={V[e]:+.2f}  -> {'Striker' if s_win[e] else 'Guard'} win"
            episodes.append((title, tr))
            summary[f"{tag}_{case}"] = meta
            vid = os.path.join(HERE, "out", "videos", f"f1_{tag}_{case}.mp4")
            try:
                render_video(tr, cfg, vid, camera="iso", speed=1.0 if case == "block" else 0.5, title=title)
            except TypeError:
                render_video(tr, cfg, vid, camera="iso", speed=0.5)
            print("wrote", vid, flush=True)
        del hv1, hv2, la1, la2
    if episodes:
        from svg.config import GameConfig
        cfg = GameConfig(n_s=1, n_g=2, M=1, planar=True, t_max=20.0)
        export_html(episodes, cfg, os.path.join(HERE, "out", "f1_replay.html"),
                    title="F1: HJ-optimal play, 1 Striker vs 1-2 Guards (MuJoCo quadrotors)")
    json.dump(summary, open(os.path.join(HERE, "out", "media_cases.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
