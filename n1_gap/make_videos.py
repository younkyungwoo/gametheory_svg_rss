"""Before/after MuJoCo quadrotor videos: 1 Striker vs 2 Guards states where the original HJ Guards miss the
interdiction on the quad (Striker wins although T0 and V predict a Guard win) and the lag-compensated Guards hit.

    python make_videos.py --fix base_gp0.15s --n_cases 2

Picks the cases from out/runs/2v1_quad_base.npz and out/runs/2v1_quad_{fix}.npz, re-runs them on the quad with
recording, saves out/traj/*.npz (svg.runner.save_traj) and renders out/videos/*.mp4 (svg.render.render_video):
one before/after side-by-side clip per case plus the two single-view clips.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import OUT, load_policy, run_batch  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fix", type=str, default="base_gp0.15s")
    ap.add_argument("--guard_pred", type=float, default=0.15)
    ap.add_argument("--n_cases", type=int, default=2)
    ap.add_argument("--ids", type=str, default="")
    ap.add_argument("--speed", type=float, default=0.25)
    a = ap.parse_args()
    from svg.runner import save_traj
    from svg.render import render_video
    import imageio.v2 as imageio

    b = np.load(os.path.join(OUT, "runs", "2v1_quad_base.npz"))
    f = np.load(os.path.join(OUT, "runs", f"2v1_quad_{a.fix}.npz"))
    if a.ids:
        ids = [int(s) for s in a.ids.split(",")]
    else:
        cand = np.nonzero((b["o"] == 1) & (f["o"] == -1) & (b["o_t0"] == -1) & (b["v0"] > 0.2) & (f["n_cross"] > 0)
                          & (b["min_d2"] > 0.27) & (b["min_d2"] < 0.6))[0]
        cand = cand[np.argsort(b["t_end"][cand])]               # shortest matches first (short clips)
        ids = [int(i) for i in cand[:a.n_cases]]
    print("cases", ids, "V0", b["v0"][ids], "base min_d2", b["min_d2"][ids])
    x0 = b["x0"][ids]
    pol = load_policy(2)
    os.makedirs(os.path.join(OUT, "traj"), exist_ok=True)
    os.makedirs(os.path.join(OUT, "videos"), exist_ok=True)
    meta_all = []
    runs = {}
    for name, kw in (("before", dict()), ("after", dict(guard_pred=a.guard_pred, guard_pred_self=True))):
        r = run_batch(x0, pol, plant="quad", record=range(len(ids)), **kw)
        runs[name] = r
    for j, e in enumerate(ids):
        paths = []
        for name in ("before", "after"):
            r = runs[name]
            tr = r["sims"][j].trajectory()
            win = "Striker" if r["s_win"][j] else "Guards"
            ev = [x for x in tr["events"] if x["kind"] in ("cross", "arrival", "friendly_g")]
            what = (f"interdiction at t = {ev[0]['t']:.2f} s" if ev and ev[0]["kind"] == "cross" else
                    f"Striker reaches the port at t = {ev[0]['t']:.2f} s" if ev and ev[0]["kind"] == "arrival" else "timeout")
            # closest Striker-Guard approach before the end, from the 500 Hz-refereed recording (50 Hz frames)
            P = np.asarray(tr["pos"]); A = np.asarray(tr["alive"])
            dd = np.linalg.norm(P[:, 1:] - P[:, :1], axis=-1)
            dmin = float(np.where(A[:, 1:] & A[:, :1], dd, np.inf).min())
            label = ("original HJ Guards" if name == "before" else f"lag-compensated Guards (V at p + {a.guard_pred:g} s * v)")
            meta = dict(study="n1_gap", case=int(e), variant=name, V0=float(b["v0"][e]), winner=win, event=what,
                        closest_approach_50Hz_frames=dmin, x0=x0[j].tolist())
            p = os.path.join(OUT, "traj", f"2v1_case{e:03d}_{name}.npz")
            save_traj(p, tr, r["cfg"], meta)
            mp4 = os.path.join(OUT, "videos", f"2v1_case{e:03d}_{name}.mp4")
            render_video(tr, r["cfg"], mp4, camera="iso", speed=a.speed, width=960, height=540,
                         title=f"{label}: {what}")
            paths.append(mp4)
            meta_all.append(meta)
            print(json.dumps(meta))
        # side-by-side clip
        A = [fr for fr in imageio.get_reader(paths[0])]
        B = [fr for fr in imageio.get_reader(paths[1])]
        n = max(len(A), len(B))
        A += [A[-1]] * (n - len(A))
        B += [B[-1]] * (n - len(B))
        fps = imageio.get_reader(paths[0]).get_meta_data().get("fps", 25)
        w = imageio.get_writer(os.path.join(OUT, "videos", f"2v1_case{e:03d}_before_after.mp4"), fps=fps,
                               codec="libx264", quality=8, macro_block_size=1)
        for fa, fb in zip(A, B):
            w.append_data(np.concatenate([fa, fb], 1))
        w.close()
    json.dump(meta_all, open(os.path.join(OUT, "videos", "cases.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
