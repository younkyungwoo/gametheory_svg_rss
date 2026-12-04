import numpy as np, json
from svg.config import GameConfig
from svg.kin import KinSim
from svg.quad import QuadSim
from svg.runner import sample_init, run_match
from f2_psro.policies import StrikerFamily, GuardFamily, STRIKER_SEEDS, GUARD_SEEDS
cfg = GameConfig()
st = json.load(open('f2_psro/out/psro_state.json'))
S = {k: np.array(v) for k, v in STRIKER_SEEDS.items()}; S['BR_S0'] = np.array(st['last_brS'])
G = {k: np.array(v) for k, v in GUARD_SEEDS.items()}; G['BR_G0'] = np.array(st['last_brG'])
for sn, th in S.items():
    E = 256
    rng = np.random.default_rng(3)
    p0 = sample_init(cfg, E, rng)
    sim = KinSim(cfg, E, record_envs=range(E))
    gth = np.stack([G[k] for k in G])[rng.integers(len(G), size=E)]
    r = run_match(sim, StrikerFamily(th), GuardFamily(gth), cfg, p0, rng=rng)
    ev = [e for e in sim.events if e['kind']=='boundary']
    where = []
    for e in ev:
        fr = sim.frames[e['env']]; k = min(range(len(fr['t'])), key=lambda k: abs(fr['t'][k]-e['t']))
        p = fr['pos'][k][e['i']]; where.append('floor' if p[2] < 0.5 else 'ceil' if p[2] > 4.5 else 'wall')
    print(f"{sn:13s} win={r['striker_win'].mean():.2f} bndS={r['boundary_s'].mean():.3f} bndG={r['boundary_g'].mean():.3f}", {w: where.count(w) for w in set(where)})
