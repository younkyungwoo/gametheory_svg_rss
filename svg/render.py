"""Offscreen MuJoCo video rendering and self-contained HTML replay.

    from svg.render import render_video, export_html
    render_video(traj, cfg, "match.mp4", camera="iso", speed=0.5)
    export_html([("match A", traj_a), ("match B", traj_b)], cfg, "replay.html")

`traj` is the dict returned by QuadSim.trajectory() / KinSim.trajectory(e) or
svg.runner.load_traj(path)[0]: t (T,), pos (T,N,3), alive/arrived (T,N),
team (N,), optional quat (T,N,4), events list.
"""
from __future__ import annotations

import json
import os

import numpy as np

from .config import GameConfig
from .model import build_xml

GREY = np.array([0.55, 0.55, 0.55, 1.0])
GREEN = np.array([0.15, 0.75, 0.30, 1.0])
RED = np.array([0.90, 0.22, 0.20, 1.0])
BLUE = np.array([0.18, 0.42, 0.90, 1.0])


def _render_positions(traj):
    """Kinematic trajectories freeze removed drones in mid-air; drop them under
    gravity for display. Quadrotor trajectories already fall physically."""
    pos = np.array(traj["pos"], float)
    if "quat" in traj and len(traj["quat"]):
        return pos
    t = np.asarray(traj["t"])
    alive = np.asarray(traj["alive"])
    T, N, _ = pos.shape
    for i in range(N):
        dead = np.nonzero(~alive[:, i])[0]
        if len(dead):
            k0 = dead[0]
            z0 = pos[k0, i, 2]
            dt = t[k0:] - t[k0]
            pos[k0:, i, :2] = pos[k0, i, :2]
            pos[k0:, i, 2] = np.maximum(0.03, z0 - 0.5 * 9.81 * dt ** 2)
    return pos


def render_video(traj, cfg: GameConfig, path, camera="iso", speed=0.5, width=1280, height=720,
                 trails=True, title=None, max_frames=None):
    os.environ.setdefault("MUJOCO_GL", "egl")
    import mujoco
    import imageio.v2 as imageio
    from PIL import Image, ImageDraw, ImageFont

    team = np.asarray(traj["team"])
    n_s = int((team == 0).sum()); n_g = int((team == 1).sum())
    model = mujoco.MjModel.from_xml_string(build_xml(cfg, n_s, n_g))
    data = mujoco.MjData(model)
    names = [f"s{i}" for i in range(n_s)] + [f"g{j}" for j in range(n_g)]
    core = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"{n}_core") for n in names]
    hull = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"{n}_hull") for n in names]
    base = [RED if team[i] == 0 else BLUE for i in range(len(names))]
    pos = _render_positions(traj)
    quat = np.asarray(traj["quat"]) if "quat" in traj and len(traj["quat"]) else None
    t = np.asarray(traj["t"]); alive = np.asarray(traj["alive"]); arrived = np.asarray(traj["arrived"])
    T, N, _ = pos.shape
    events = traj.get("events", [])
    renderer = mujoco.Renderer(model, height, width)
    opt = mujoco.MjvOption()
    opt.geomgroup[1] = 1
    fps = max(1, int(round(speed / cfg.dt_ctrl))) if speed >= 0.05 else 10
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 26)
    except Exception:
        font = ImageFont.load_default()
    writer = imageio.get_writer(path, fps=fps, codec="libx264", quality=8, macro_block_size=1)
    trail_len = int(1.0 / cfg.dt_ctrl)
    ev_pts = [(e["t"], e) for e in events if e["kind"] != "boundary"]
    frames = range(T) if max_frames is None else range(min(T, max_frames))
    for k in frames:
        qp = data.qpos.reshape(N, 7)
        qp[:, :3] = pos[k]
        qp[:, 3:] = quat[k] if quat is not None else [1, 0, 0, 0]
        for i in range(N):
            c = GREY if not alive[k, i] else (GREEN if arrived[k, i] else base[i])
            model.geom_rgba[core[i]] = c
            model.geom_rgba[hull[i]] = np.r_[c[:3], 0.0 if not alive[k, i] else 0.35]
        mujoco.mj_forward(model, data)
        renderer.update_scene(data, camera=camera, scene_option=opt)
        scn = renderer.scene
        if trails:
            for i in range(N):
                k0 = max(0, k - trail_len)
                for kk in range(k0, k, 2):
                    if not alive[kk, i] or scn.ngeom >= scn.maxgeom - 50:
                        continue
                    a = 0.15 + 0.6 * (kk - k0) / max(1, k - k0)
                    rgba = np.r_[base[i][:3], a].astype(np.float32)
                    mujoco.mjv_initGeom(scn.geoms[scn.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE,
                                        np.array([0.025, 0, 0]), pos[kk, i], np.eye(3).ravel(), rgba)
                    scn.ngeom += 1
        for (te, e) in ev_pts:   # interdiction / arrival flashes
            if 0 <= t[k] - te < 0.35 and scn.ngeom < scn.maxgeom:
                i = e["i"]
                ke = int(np.clip(np.searchsorted(t, te), 0, T - 1))
                r = 0.15 + 1.2 * (t[k] - te)
                col = [1, 0.8, 0.1, 0.45] if e["kind"] == "cross" else ([0.2, 0.9, 0.3, 0.45] if e["kind"] == "arrival" else [0.6, 0, 0.8, 0.45])
                mujoco.mjv_initGeom(scn.geoms[scn.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE,
                                    np.array([r, 0, 0]), pos[ke, i], np.eye(3).ravel(), np.array(col, np.float32))
                scn.ngeom += 1
        img = Image.fromarray(renderer.render())
        dr = ImageDraw.Draw(img)
        a_s = int((alive[k, :n_s] & ~arrived[k, :n_s]).sum()); a_g = int(alive[k, n_s:].sum())
        arr = int(arrived[k, :n_s].sum())
        txt = f"t = {t[k]:5.2f} s   Strikers {a_s}/{n_s}   Guards {a_g}/{n_g}   arrivals {arr}/{cfg.M}"
        if title:
            bb = dr.textbbox((20, 16), title, font=font)
            dr.rectangle((bb[0] - 8, bb[1] - 6, bb[2] + 8, bb[3] + 6), fill=(255, 255, 255))
            dr.text((20, 16), title, fill=(20, 20, 20), font=font)
        line = txt + f"   ({speed:g}x)"
        bb = dr.textbbox((20, height - 44), line, font=font)
        dr.rectangle((bb[0] - 8, bb[1] - 6, bb[2] + 8, bb[3] + 6), fill=(255, 255, 255))
        dr.text((20, height - 44), line, fill=(20, 20, 20), font=font)
        writer.append_data(np.asarray(img))
    # hold last frame 1 s
    for _ in range(fps):
        writer.append_data(np.asarray(img))
    writer.close()
    renderer.close()
    return path


# ---------------------------------------------------------------- HTML replay
def _episode_json(name, traj, cfg):
    pos = _render_positions(traj)
    T, N, _ = pos.shape
    alive = np.asarray(traj["alive"]).astype(int)
    arrived = np.asarray(traj["arrived"]).astype(int)
    return dict(
        name=name, N=N, T=T, team=[int(x) for x in np.asarray(traj["team"])],
        t=[round(float(x), 3) for x in np.asarray(traj["t"])],
        pos=[round(float(x), 3) for x in pos.reshape(-1)],
        alive="".join(str(x) for x in alive.reshape(-1)),
        arrived="".join(str(x) for x in arrived.reshape(-1)),
        events=[dict(t=round(float(e["t"]), 3), i=int(e["i"]), j=int(e["j"]), kind=e["kind"]) for e in traj.get("events", [])],
        plant=traj.get("plant", ""),
    )


def export_html(episodes, cfg: GameConfig, path, title="Strike vs Guard replay"):
    """episodes: list of (name, traj). Writes one self-contained HTML file (no network needed)."""
    data = dict(
        cfg=dict(half=cfg.half, H=cfg.arena_h, port=list(cfg.port()), r_port=cfg.r_port, rho=cfg.rho,
                 d_c=cfg.d_c, r=cfg.r_drone, v_s=cfg.v_s, v_g=cfg.v_g, M=cfg.M, dt=cfg.dt_ctrl),
        episodes=[_episode_json(n, tr, cfg) for n, tr in episodes],
    )
    html = _HTML.replace("__TITLE__", title).replace("__DATA__", json.dumps(data, separators=(",", ":")))
    with open(path, "w") as f:
        f.write(html)
    return path


_HTML = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>__TITLE__</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
 body{font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;margin:0;background:#f6f7f9;color:#1d2330}
 header{padding:10px 16px;background:#fff;border-bottom:1px solid #dde1e7;display:flex;gap:16px;align-items:center;flex-wrap:wrap}
 h1{font-size:17px;margin:0 12px 0 0;font-weight:600}
 .wrap{display:flex;gap:12px;padding:12px;flex-wrap:wrap}
 .panel{background:#fff;border:1px solid #dde1e7;border-radius:8px;padding:8px}
 .panel h2{font-size:13px;margin:0 0 6px 4px;color:#5a6374;font-weight:600}
 canvas{display:block;cursor:grab}
 #info{min-width:250px;max-width:320px;font-size:13px;line-height:1.5}
 #log{max-height:330px;overflow:auto;font-family:ui-monospace,Menlo,monospace;font-size:12px}
 label{font-size:13px;user-select:none} select,button{font-size:13px}
 input[type=range]{width:340px}
 .k{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:5px;vertical-align:middle}
</style></head><body>
<header>
 <h1>__TITLE__</h1>
 <select id="ep"></select>
 <button id="play">&#9654; Play</button>
 <input id="slider" type="range" min="0" max="0" value="0">
 <span id="tlabel">t = 0.00 s</span>
 <label>speed <select id="speed"><option>0.1</option><option>0.25</option><option selected>0.5</option><option>1</option><option>2</option></select></label>
 <label><input type="checkbox" id="trails" checked> trails</label>
 <label><input type="checkbox" id="dom" checked> dominance regions</label>
 <label><input type="checkbox" id="rings"> d<sub>c</sub> rings</label>
</header>
<div class="wrap">
 <div class="panel"><h2>Top view (x–y)</h2><canvas id="top" width="560" height="560"></canvas></div>
 <div class="panel"><h2>3-D view — drag to orbit, wheel to zoom</h2><canvas id="iso" width="560" height="560"></canvas></div>
 <div class="panel" id="info">
  <div><span class="k" style="background:#e5383b"></span>Striker &nbsp;<span class="k" style="background:#2e6be6"></span>Guard &nbsp;<span class="k" style="background:#26bf4d"></span>arrived &nbsp;<span class="k" style="background:#999"></span>removed</div>
  <div id="stats" style="margin-top:8px"></div>
  <div style="margin-top:8px;color:#5a6374">Dominance region of Guard i w.r.t. its nearest Striker: {p : |p−p<sub>G</sub>| − d<sub>c</sub> ≤ ρ |p−p<sub>S</sub>|} (in-plane slice).</div>
  <h2 style="margin-top:10px">Events</h2><div id="log"></div>
 </div>
</div>
<script>
const D = __DATA__;
const C = D.cfg, rho = C.rho;
let ep = 0, k = 0, playing = false, last = null, acc = 0;
let yaw = -0.75, pitch = 0.55, zoom = 1.0;
const $ = id => document.getElementById(id);
D.episodes.forEach((e, i) => { const o = document.createElement('option'); o.value = i; o.text = e.name + (e.plant ? '  [' + e.plant + ']' : ''); $('ep').appendChild(o); });
function E() { return D.episodes[ep]; }
function P(kk, i) { const e = E(), b = (kk * e.N + i) * 3; return [e.pos[b], e.pos[b + 1], e.pos[b + 2]]; }
function alive(kk, i) { return E().alive[kk * E().N + i] === '1'; }
function arrived(kk, i) { return E().arrived[kk * E().N + i] === '1'; }
function color(kk, i, a) {
  if (!alive(kk, i)) return `rgba(150,150,150,${a})`;
  if (arrived(kk, i)) return `rgba(38,191,77,${a})`;
  return E().team[i] === 0 ? `rgba(229,56,59,${a})` : `rgba(46,107,230,${a})`;
}
function setEp(i) { ep = +i; k = 0; $('slider').max = E().T - 1; $('slider').value = 0; draw(); }
// ---- top view
const top = $('top'), tc = top.getContext('2d');
const S = top.width / (2 * C.half + 1.0);
function tx(p) { return [(p[0] + C.half + 0.5) * S, top.height - (p[1] + C.half + 0.5) * S]; }
function ovalPts(pg, ps) {   // boundary of {p: |p-pg| - dc <= rho |p-ps|} in the x-y plane
  const pts = [], d = [pg[0] - ps[0], pg[1] - ps[1]], dd = d[0] * d[0] + d[1] * d[1];
  for (let a = 0; a <= 2 * Math.PI + 1e-6; a += Math.PI / 60) {
    const e = [Math.cos(a), Math.sin(a)], de = d[0] * e[0] + d[1] * e[1];
    const B = C.d_c + rho * rho * de, A = 1 - rho * rho, Cc = C.d_c * C.d_c - rho * rho * dd;
    const disc = B * B - A * Cc; if (disc < 0) continue;
    const r = (B + Math.sqrt(disc)) / A; pts.push([pg[0] + r * e[0], pg[1] + r * e[1]]);
  }
  return pts;
}
function drawTop() {
  const e = E(); tc.clearRect(0, 0, top.width, top.height);
  tc.fillStyle = '#fafbfc'; const a0 = tx([-C.half, C.half]); tc.fillRect(a0[0], a0[1], 2 * C.half * S, 2 * C.half * S);
  tc.strokeStyle = '#e6e9ee'; tc.lineWidth = 1;
  for (let g = -C.half; g <= C.half; g += 1) { let p = tx([g, -C.half]), q = tx([g, C.half]); tc.beginPath(); tc.moveTo(p[0], p[1]); tc.lineTo(q[0], q[1]); tc.stroke(); p = tx([-C.half, g]); q = tx([C.half, g]); tc.beginPath(); tc.moveTo(p[0], p[1]); tc.lineTo(q[0], q[1]); tc.stroke(); }
  tc.strokeStyle = '#555'; tc.lineWidth = 2; tc.strokeRect(a0[0], a0[1], 2 * C.half * S, 2 * C.half * S);
  const pc = tx(C.port); tc.fillStyle = 'rgba(38,191,77,0.18)'; tc.strokeStyle = 'rgba(38,150,60,0.9)';
  tc.beginPath(); tc.arc(pc[0], pc[1], C.r_port * S, 0, 7); tc.fill(); tc.stroke();
  if ($('dom').checked) {
    for (let j = 0; j < e.N; j++) {
      if (e.team[j] !== 1 || !alive(k, j)) continue;
      let best = -1, bd = 1e9; const pg = P(k, j);
      for (let i = 0; i < e.N; i++) { if (e.team[i] !== 0 || !alive(k, i) || arrived(k, i)) continue; const ps = P(k, i); const dd = Math.hypot(pg[0] - ps[0], pg[1] - ps[1]); if (dd < bd) { bd = dd; best = i; } }
      if (best < 0) continue;
      const pts = ovalPts(pg, P(k, best)); if (!pts.length) continue;
      tc.fillStyle = 'rgba(46,107,230,0.07)'; tc.strokeStyle = 'rgba(46,107,230,0.45)'; tc.lineWidth = 1;
      tc.beginPath(); pts.forEach((p, n) => { const q = tx(p); n ? tc.lineTo(q[0], q[1]) : tc.moveTo(q[0], q[1]); }); tc.closePath(); tc.fill(); tc.stroke();
    }
  }
  if ($('trails').checked) {
    for (let i = 0; i < e.N; i++) {
      tc.strokeStyle = color(k, i, 0.45); tc.lineWidth = 1.5; tc.beginPath(); let started = false;
      for (let kk = 0; kk <= k; kk++) { if (!alive(kk, i) && kk > 0 && !alive(kk - 1, i)) break; const q = tx(P(kk, i)); started ? tc.lineTo(q[0], q[1]) : tc.moveTo(q[0], q[1]); started = true; }
      tc.stroke();
    }
  }
  for (let i = 0; i < e.N; i++) {
    const q = tx(P(k, i)); tc.fillStyle = color(k, i, 1); tc.beginPath(); tc.arc(q[0], q[1], Math.max(4, C.r * S), 0, 7); tc.fill();
    if ($('rings').checked && alive(k, i)) { tc.strokeStyle = color(k, i, 0.5); tc.beginPath(); tc.arc(q[0], q[1], C.d_c * S, 0, 7); tc.stroke(); }
    tc.fillStyle = '#fff'; tc.font = 'bold 10px sans-serif'; tc.textAlign = 'center'; tc.textBaseline = 'middle';
    tc.fillText((e.team[i] === 0 ? 'S' : 'G') + (e.team[i] === 0 ? i : i - e.team.filter(x => x === 0).length), q[0], q[1]);
  }
}
// ---- 3D view
const iso = $('iso'), ic = iso.getContext('2d');
function proj(p) {
  const x = p[0], y = p[1], z = p[2] - C.H / 2;
  const cy = Math.cos(yaw), sy = Math.sin(yaw), cp = Math.cos(pitch), sp = Math.sin(pitch);
  const x1 = cy * x - sy * y, y1 = sy * x + cy * y;
  const y2 = cp * y1 - sp * z, z2 = sp * y1 + cp * z;
  const dist = 19 / zoom, f = iso.width * 0.95; const depth = dist + y2;
  return [iso.width / 2 + f * x1 / depth, iso.height / 2 - f * z2 / depth, depth, f / depth];
}
function line3(a, b, col, w) { const p = proj(a), q = proj(b); ic.strokeStyle = col; ic.lineWidth = w; ic.beginPath(); ic.moveTo(p[0], p[1]); ic.lineTo(q[0], q[1]); ic.stroke(); }
function drawIso() {
  const e = E(); ic.clearRect(0, 0, iso.width, iso.height); const h = C.half, H = C.H;
  for (let g = -h; g <= h; g += 1) { line3([g, -h, 0], [g, h, 0], '#eceef2', 1); line3([-h, g, 0], [h, g, 0], '#eceef2', 1); }
  const cs = [[-h, -h], [h, -h], [h, h], [-h, h]];
  for (let n = 0; n < 4; n++) { const a = cs[n], b = cs[(n + 1) % 4]; line3([a[0], a[1], 0], [b[0], b[1], 0], '#777', 1.5); line3([a[0], a[1], H], [b[0], b[1], H], '#bbb', 1); line3([a[0], a[1], 0], [a[0], a[1], H], '#bbb', 1); }
  const pp = proj(C.port); ic.fillStyle = 'rgba(38,191,77,0.16)'; ic.strokeStyle = 'rgba(38,150,60,0.8)';
  ic.beginPath(); ic.arc(pp[0], pp[1], C.r_port * pp[3], 0, 7); ic.fill(); ic.stroke();
  if ($('trails').checked) {
    for (let i = 0; i < e.N; i++) { ic.strokeStyle = color(k, i, 0.4); ic.lineWidth = 1.5; ic.beginPath(); let s = false;
      for (let kk = 0; kk <= k; kk++) { const q = proj(P(kk, i)); s ? ic.lineTo(q[0], q[1]) : ic.moveTo(q[0], q[1]); s = true; } ic.stroke(); }
  }
  const order = [...Array(e.N).keys()].sort((a, b) => proj(P(k, b))[2] - proj(P(k, a))[2]);
  for (const i of order) {
    const p = P(k, i), q = proj(p), g = proj([p[0], p[1], 0]);
    ic.strokeStyle = 'rgba(0,0,0,0.12)'; ic.beginPath(); ic.moveTo(q[0], q[1]); ic.lineTo(g[0], g[1]); ic.stroke();
    ic.fillStyle = 'rgba(0,0,0,0.10)'; ic.beginPath(); ic.ellipse(g[0], g[1], C.r * g[3], C.r * g[3] * 0.5, 0, 0, 7); ic.fill();
    ic.fillStyle = color(k, i, 1); ic.beginPath(); ic.arc(q[0], q[1], Math.max(3, C.r * q[3]), 0, 7); ic.fill();
  }
}
function drawInfo() {
  const e = E(); let as = 0, ns = 0, ag = 0, ng = 0, arr = 0;
  for (let i = 0; i < e.N; i++) { if (e.team[i] === 0) { ns++; if (alive(k, i) && !arrived(k, i)) as++; if (arrived(k, i)) arr++; } else { ng++; if (alive(k, i)) ag++; } }
  const res = arr >= C.M ? 'Striker win' : (k === e.T - 1 ? 'Guard win' : '');
  $('stats').innerHTML = `<b>t = ${e.t[k].toFixed(2)} s</b><br>Strikers active ${as}/${ns} &nbsp; Guards ${ag}/${ng}<br>Arrivals ${arr} / M=${C.M} &nbsp; <b>${res}</b><br>ρ = v<sub>G</sub>/v<sub>S</sub> = ${rho.toFixed(3)}, d<sub>c</sub> = ${C.d_c} m`;
  const lab = i => (e.team[i] === 0 ? 'S' + i : 'G' + (i - e.team.filter(x => x === 0).length));
  $('log').innerHTML = e.events.filter(v => v.t <= e.t[k] + 1e-9).map(v => `${v.t.toFixed(2)}s  ${v.kind.padEnd(10)} ${lab(v.i)}${v.j >= 0 ? ' × ' + lab(v.j) : ''}`).join('<br>') || '<span style="color:#999">none yet</span>';
  $('tlabel').textContent = `t = ${e.t[k].toFixed(2)} s`;
}
function draw() { drawTop(); drawIso(); drawInfo(); $('slider').value = k; }
function tick(ts) {
  if (!playing) return; if (last === null) last = ts; acc += (ts - last) / 1000 * parseFloat($('speed').value); last = ts;
  const e = E(); while (acc >= C.dt && k < e.T - 1) { acc -= C.dt; k++; }
  if (k >= e.T - 1) { playing = false; $('play').innerHTML = '&#9654; Play'; }
  draw(); requestAnimationFrame(tick);
}
$('play').onclick = () => { if (k >= E().T - 1) k = 0; playing = !playing; $('play').innerHTML = playing ? '&#10073;&#10073; Pause' : '&#9654; Play'; last = null; acc = 0; if (playing) requestAnimationFrame(tick); };
$('slider').oninput = ev => { k = +ev.target.value; draw(); };
$('ep').onchange = ev => setEp(ev.target.value);
['trails', 'dom', 'rings'].forEach(id => $(id).onchange = draw);
let drag = null;
iso.onmousedown = ev => drag = [ev.clientX, ev.clientY, yaw, pitch];
window.onmouseup = () => drag = null;
window.onmousemove = ev => { if (!drag) return; yaw = drag[2] + (ev.clientX - drag[0]) * 0.01; pitch = Math.max(-0.2, Math.min(1.45, drag[3] + (ev.clientY - drag[1]) * 0.01)); draw(); };
iso.onwheel = ev => { ev.preventDefault(); zoom *= ev.deltaY < 0 ? 1.1 : 1 / 1.1; draw(); };
window.onkeydown = ev => { if (ev.code === 'Space') { ev.preventDefault(); $('play').click(); } if (ev.code === 'ArrowRight') { k = Math.min(E().T - 1, k + 1); draw(); } if (ev.code === 'ArrowLeft') { k = Math.max(0, k - 1); draw(); } };
setEp(0);
</script></body></html>
"""
