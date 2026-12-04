import numpy as np, json, sys
from svg.config import GameConfig
from svg.quad import QuadSim
from svg.runner import sample_init, run_match
from f2_psro.policies import StrikerFamily, GuardFamily, STRIKER_SEEDS, GUARD_SEEDS
cfg = GameConfig()
sn = sys.argv[1]; gn = sys.argv[2]
th = np.array(STRIKER_SEEDS[sn]); gth = np.array(GUARD_SEEDS[gn])
rng = np.random.default_rng(0)
p0 = sample_init(cfg, 20, rng)
out = []
for e in range(20):
    sim = QuadSim(cfg, record=True)
    r = run_match(sim, StrikerFamily(th), GuardFamily(gth), cfg, p0[e:e+1], rng=np.random.default_rng(e))
    tr = sim.trajectory()
    for ev in sim.events:
        if ev['kind'] == 'boundary':
            k = int(np.argmin(np.abs(tr['t'] - ev['t'])))
            p = tr['pos'][k][ev['i']]; q = tr['quat'][k][ev['i']]
            vel = (tr['pos'][k][ev['i']] - tr['pos'][max(k-1,0)][ev['i']]) / 0.02
            out.append((e, ev['i'], round(ev['t'],2), np.round(p,2).tolist(), np.round(vel,1).tolist()))
print(sn, gn, out)
