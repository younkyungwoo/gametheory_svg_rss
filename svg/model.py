"""MuJoCo MJCF for the SvG arena with N full 6-DoF quadrotors.

Each drone is a free rigid body (mass 0.6 kg) with four rotor thrust
actuators (site-based, thrust along body z plus reaction yaw torque).
Drone-drone physical contact is disabled: interdiction is refereed in
software at d_c (the "virtual collision" rule of the tech report), so
contact forces never interfere with the game. Drones do collide with the floor
(dead drones fall and rest there).
"""
from __future__ import annotations

import numpy as np

from .config import GameConfig

# quadrotor physical parameters (shared with the controller)
QUAD = dict(
    mass=0.6,
    arm=0.10,             # motor distance from center (m)
    inertia=(3.0e-3, 3.0e-3, 5.0e-3),
    f_max=4.5,            # per-motor max thrust (N): thrust/weight ~ 3.1
    k_yaw=0.016,          # reaction torque per unit thrust (m)
)

STRIKER_RGBA = "0.90 0.22 0.20 1"
GUARD_RGBA = "0.18 0.42 0.90 1"


def _drone_xml(name: str, rgba: str, cfg: GameConfig, pos) -> str:
    a = QUAD["arm"] / np.sqrt(2)
    r = cfg.r_drone
    m = QUAD["mass"]
    ix, iy, iz = QUAD["inertia"]
    rotors = ""
    for k, (sx, sy) in enumerate([(1, 1), (-1, 1), (-1, -1), (1, -1)]):
        rotors += (
            f'<site name="{name}_m{k}" pos="{sx*a:.4f} {sy*a:.4f} 0.012" size="0.005"/>'
            f'<geom name="{name}_prop{k}" type="cylinder" pos="{sx*a:.4f} {sy*a:.4f} 0.016" '
            f'size="0.048 0.002" rgba="0.15 0.15 0.15 0.55" contype="0" conaffinity="0" mass="0"/>'
        )
    return f"""
    <body name="{name}" pos="{pos[0]} {pos[1]} {pos[2]}">
      <freejoint name="{name}_jnt"/>
      <inertial pos="0 0 0" mass="{m}" diaginertia="{ix} {iy} {iz}"/>
      <geom name="{name}_core" type="box" size="0.035 0.035 0.012" rgba="{rgba}" contype="2" conaffinity="1" mass="0"/>
      <geom name="{name}_arm1" type="capsule" fromto="{-a} {-a} 0.006 {a} {a} 0.006" size="0.006" rgba="0.2 0.2 0.2 1" contype="0" conaffinity="0" mass="0"/>
      <geom name="{name}_arm2" type="capsule" fromto="{-a} {a} 0.006 {a} {-a} 0.006" size="0.006" rgba="0.2 0.2 0.2 1" contype="0" conaffinity="0" mass="0"/>
      <geom name="{name}_hull" type="sphere" size="{r}" rgba="{rgba[:-1]}0.13" contype="0" conaffinity="0" mass="0" group="1"/>
      {rotors}
    </body>"""


def build_xml(cfg: GameConfig, n_s: int | None = None, n_g: int | None = None) -> str:
    n_s = cfg.n_s if n_s is None else n_s
    n_g = cfg.n_g if n_g is None else n_g
    h, H = cfg.half, cfg.arena_h
    pc = cfg.port()
    # arena edges (visual only)
    edges = []
    corners = [(-h, -h), (h, -h), (h, h), (-h, h)]
    for z in (0.0, H):
        for k in range(4):
            (x0, y0), (x1, y1) = corners[k], corners[(k + 1) % 4]
            edges.append((x0, y0, z, x1, y1, z))
    for (x, y) in corners:
        edges.append((x, y, 0.0, x, y, H))
    edge_xml = "".join(
        f'<geom type="capsule" fromto="{e[0]} {e[1]} {e[2]} {e[3]} {e[4]} {e[5]}" size="0.015" '
        f'rgba="0.6 0.6 0.6 0.8" contype="0" conaffinity="0"/>' for e in edges)
    drones = ""
    for i in range(n_s):
        drones += _drone_xml(f"s{i}", STRIKER_RGBA, cfg, (-h + 0.5, -h + 0.5 + 0.6 * i, 1.0))
    for j in range(n_g):
        drones += _drone_xml(f"g{j}", GUARD_RGBA, cfg, (h - 0.5, -h + 0.5 + 0.6 * j, 1.0))
    acts = ""
    for name in [f"s{i}" for i in range(n_s)] + [f"g{j}" for j in range(n_g)]:
        for k, sgn in enumerate([1, -1, 1, -1]):
            acts += (f'<motor name="{name}_u{k}" site="{name}_m{k}" ctrllimited="true" '
                     f'ctrlrange="0 {QUAD["f_max"]}" gear="0 0 1 0 0 {sgn*QUAD["k_yaw"]}"/>')
    return f"""
<mujoco model="strike_vs_guard">
  <option timestep="{cfg.dt_phys}" gravity="0 0 -9.81" integrator="RK4">
    <flag contact="enable"/>
  </option>
  <visual>
    <global offwidth="1920" offheight="1080" azimuth="135" elevation="-30"/>
    <quality shadowsize="4096"/>
    <headlight ambient="0.45 0.45 0.45" diffuse="0.55 0.55 0.55"/>
    <map znear="0.01" zfar="100"/>
  </visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.97 0.98 1.0" rgb2="0.78 0.84 0.92" width="512" height="3072"/>
    <texture name="grid" type="2d" builtin="checker" rgb1="0.93 0.93 0.93" rgb2="0.85 0.85 0.85" width="512" height="512"/>
    <material name="floor" texture="grid" texrepeat="10 10" reflectance="0.05"/>
  </asset>
  <worldbody>
    <light pos="0 0 12" dir="0 0 -1" diffuse="0.5 0.5 0.5" castshadow="false"/>
    <geom name="floor" type="plane" size="{h+1} {h+1} 0.1" material="floor" contype="1" conaffinity="1"/>
    {edge_xml}
    <geom name="port" type="sphere" pos="{pc[0]} {pc[1]} {pc[2]}" size="{cfg.r_port}" rgba="0.15 0.75 0.30 0.18" contype="0" conaffinity="0"/>
    <camera name="iso" pos="{-h-3.2} {-h-3.2} {H+3.6}" xyaxes="1 -1 0 0.42 0.42 0.8" fovy="52"/>
    <camera name="top" pos="0 0 {h*2.6}" xyaxes="1 0 0 0 1 0" fovy="45"/>
    {drones}
  </worldbody>
  <actuator>{acts}</actuator>
</mujoco>"""
