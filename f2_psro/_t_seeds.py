import numpy as np, time
from svg.config import GameConfig
from svg.kin import KinSim
from svg.runner import sample_init, run_match, summarize
from f2_psro.policies import StrikerFamily, GuardFamily, STRIKER_SEEDS, GUARD_SEEDS
cfg = GameConfig()
E = 64
for sn, st in STRIKER_SEEDS.items():
    for gn, gt in GUARD_SEEDS.items():
        rng = np.random.default_rng(1)
        p0 = sample_init(cfg, E, rng)
        t0 = time.time()
        r = run_match(KinSim(cfg, E), StrikerFamily(st), GuardFamily(gt), cfg, p0, rng=rng)
        s = summarize(r)
        print(f"{sn:13s} {gn:12s} win={s['striker_win_rate']:.2f} exch={s['exchanges_per_match']:.2f} ff={s['friendly_fire_per_match']:.2f} bnd={s['boundary_exits_per_match']:.2f} dl={s['deadlocks_per_match']:.2f} tend={r['t_end'].mean():.1f} wall={time.time()-t0:.1f}s")
