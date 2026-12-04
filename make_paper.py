"""Collect the three formulations' outputs into ~/svg_sim/preliminary_results/ (tracked in git).

    python make_paper.py

preliminary_results/figs/      selected figures (PDF + PNG) from f1_hj/out, f2_psro/out, f3_exploit/out
preliminary_results/videos/    all MuJoCo quadrotor MP4s
preliminary_results/traj/      all saved trajectories (.npz) -> replay with  DISPLAY=:0 python -m svg.viewer replay preliminary_results/traj/*.npz
preliminary_results/replay_*.html  self-contained browser replays (one per team size)
preliminary_results/tables/    LaTeX table snippets
"""
from __future__ import annotations

import glob
import os
import shutil

from svg.runner import load_traj
from svg.render import export_html

ROOT = os.path.dirname(os.path.abspath(__file__))
P = os.path.join(ROOT, "preliminary_results")

SOURCES = {
    "F1": dict(traj=["f1_hj/out/traj/*.npz"], vid=["f1_hj/out/videos/*.mp4"],
               figs=["f1_hj/out/fig_*.pdf", "f1_hj/out/fig_*.png"], tex=["f1_hj/out/*.tex"]),
    "F2": dict(traj=["f2_psro/out/videos/*.npz", "f2_psro/out/traj/*.npz"], vid=["f2_psro/out/videos/*.mp4"],
               figs=["f2_psro/out/fig_*.pdf", "f2_psro/out/fig_*.png", "f2_psro/out/*.pdf"], tex=["f2_psro/out/*.tex"]),
    "F3": dict(traj=["f3_exploit/out/mujoco/*.npz"], vid=["f3_exploit/out/mujoco/*.mp4"],
               figs=["f3_exploit/out/f3_*_k1.pdf", "f3_exploit/out/f3_*_k2.pdf",
                     "f3_exploit/out/f3_*_k1.png", "f3_exploit/out/f3_*_k2.png"], tex=["f3_exploit/out/f3_table_k[12].tex"]),
}


def _glob(pats):
    out = []
    for p in pats:
        out += sorted(glob.glob(os.path.join(ROOT, p)))
    return list(dict.fromkeys(out))


def main():
    for sub in ("figs", "videos", "traj", "tables"):
        os.makedirs(os.path.join(P, sub), exist_ok=True)
    episodes, cfg0 = {}, {}
    for tag, src in SOURCES.items():
        for kind, sub in (("figs", "figs"), ("vid", "videos"), ("tex", "tables"), ("traj", "traj")):
            for f in _glob(src[kind]):
                shutil.copy2(f, os.path.join(P, sub, f"{tag}_{os.path.basename(f)}"))
        for f in _glob(src["traj"]):
            tr, cfg, meta = load_traj(f)
            name = f"{tag}: {os.path.splitext(os.path.basename(f))[0]}"
            if meta.get("desc"):
                name += f" — {meta['desc']}"
            team = tr["team"]
            key = (int((team == 0).sum()), int((team == 1).sum()), cfg.planar)
            episodes.setdefault(key, []).append((name, tr))
            cfg0.setdefault(key, cfg)
    # one gallery per team-size/geometry (the HTML shares one config per file)
    for key, eps in episodes.items():
        n_s, n_g, planar = key
        fn = os.path.join(P, f"replay_{n_s}S_vs_{n_g}G{'_planar' if planar else ''}.html")
        export_html(eps, cfg0[key], fn, title=f"Strike vs Guard — {n_s} Striker(s) vs {n_g} Guard(s)"
                    + (" (planar)" if planar else " (3-D)"))
        print("wrote", fn, len(eps), "matches")
    for sub in ("figs", "videos", "traj", "tables"):
        print(sub, len(os.listdir(os.path.join(P, sub))))


if __name__ == "__main__":
    main()
