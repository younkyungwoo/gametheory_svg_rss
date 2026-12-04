# Value-file status (F1 workstream) — updated 02:10 server time

* `V_2v1.npy` (float32, 19 GB, mtime 02:03) is now the CALIBRATED 2v1 value:
  Godunov upwind, g_scale = 5, N = 41 (dx = 0.25 m = d_c), horizon 3.875 s (max|dV|/dt = 2.4e-4),
  solve 142 s on GPU. frac(V<=0) = 0.598.  See `V_2v1_grid.json` (cfg.scheme = "godunov", cfg.g_scale = 5).
* `V_2v1_fp16.npy` (+ `V_2v1_fp16_grid.json`): same values cast to float16 (9.5 GB). Load with
  `HJValue.load("out/V_2v1_fp16.npy", dtype="float16")` — this is the recommended copy for F3.
* The old LF / g_scale = 16 value (13.6 % containment violations on arrives-first states, 17.8 %
  misclassification) was moved to `out/old/V_2v1_lf_g16.npy`. Anything computed with it before 02:03
  (incl. F3 runs started before the 01:50 restart) should be re-run.
* `V_1v1.npz` (N = 151, LF, g_scale = 16, horizon 14 s) is unchanged.
