"""Quick checks of pwfs_env_test.

    python clauding/pwfs_env_test/check_env.py [--n 400] [--gains 0 0.3 0.5] [--device auto]

    OOPAO_BACKEND=cpu  python ...      force NumPy (default 'auto': CuPy when a GPU is visible)
    OOPAO_GPU_RESIDENT=1 python ...    keep the optical arrays on the GPU between objects

1. Backend, pyramid size, interaction matrix condition number.
2. Reconstruction: known KL coefficients on the DM, flat wavefront otherwise -> observation vs truth.
3. Closed loop on the evolving atmosphere, integrator action = gain * observation (gain 0 = open loop), with the
   time per step split into atmosphere update and the rest.
4. The same open loop replayed from a pre-computed OPD sequence: same turbulence, time per step.
"""

import argparse
import os
os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')   # two OpenMP runtimes in the conda env (torch and numpy): without it, OMP Error #15
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from pwfs_env_test import pwfs_env_test, OOPAO_GPU, xp


def sync():
    if OOPAO_GPU:
        xp.cuda.Stream.null.synchronize()
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def closed_loop(env, gain, n, atm_OPD=None):
    env.reset(atm_OPD, seed=env.seed)
    obs = env.flatten_dm()
    strehl, t = [], []
    for k in range(n):
        sync(); t0 = time.perf_counter()
        obs, info = env.step(gain * obs, atm_OPD)
        sync(); t.append(time.perf_counter() - t0)
        strehl.append(info['strehl'])
    return np.array(strehl), 1e3 * np.median(t)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=400)
    ap.add_argument('--gains', type=float, nargs='+', default=[0.0, 0.3, 0.5])
    ap.add_argument('--device', default='auto')
    args = ap.parse_args()

    t0 = time.perf_counter()
    env = pwfs_env_test(device=args.device)
    res = []
    res.append('OOPAO backend %s (OOPAO_BACKEND=%s, OOPAO_GPU_RESIDENT=%s), torch device %s, built in %.0f s'
               % ('GPU' if env.oopao_gpu else 'CPU', os.environ.get('OOPAO_BACKEND'), os.environ.get('OOPAO_GPU_RESIDENT', '0'),
                  env.device, time.perf_counter() - t0))
    s = np.linalg.svd(env.im, compute_uv=False)
    res.append('pyramid %d signals, camera %s, %d valid actuators, %d KL modes, IM condition number %.1f, stroke %.3g'
               % (env.wfs.nSignal, env.wfs.cam.frame.shape, env.dm.nValidAct, env.n_modes, s[0] / s[-1], env.calib_stroke))

    # reconstruction of a known DM shape on a flat wavefront (loop camera, noise on)
    rng = np.random.default_rng(0)
    flat = np.zeros((1,) + env.tel.pupil.shape)
    env.reset(flat, seed=env.seed)
    for amp in [0.3, 1.0, 3.0]:
        c = amp * env.calib_stroke * rng.standard_normal(env.n_modes)
        env.dm.coefs = env.M2C_CL @ c
        env._propagate()
        _, cmd = env._measure()
        cmd, truth = cmd.cpu().numpy(), env.M2C_CL @ c
        opd = 1e9 * np.std(np.asarray(env.src.OPD_no_pupil if not OOPAO_GPU or not hasattr(env.src.OPD_no_pupil, 'get')
                                      else env.src.OPD_no_pupil.get())[env.tel.pupil == 1])
        res.append('DM shape of %4.0f nm rms: relative reconstruction error %.3f, gain %.3f'
                   % (opd, np.linalg.norm(cmd - truth) / np.linalg.norm(truth), float(cmd @ truth / (truth @ truth))))

    # time of the atmosphere update alone
    env.reset(None, seed=env.seed)
    sync(); t0 = time.perf_counter()
    for _ in range(30):
        env.atm.update()
    sync(); t_atm = 1e3 * (time.perf_counter() - t0) / 30

    for gain in args.gains:
        strehl, ms = closed_loop(env, gain, args.n)
        res.append('evolving atmosphere, gain %.2f: Strehl last half %.3f (first 50 frames %.3f) | %.1f ms per step (atm.update %.1f ms)'
                   % (gain, strehl[args.n // 2:].mean(), strehl[:50].mean(), ms, t_atm))

    sync(); t0 = time.perf_counter()
    seq = env.generate_atmosphere(nLoop=args.n)
    sync(); t_gen = 1e3 * (time.perf_counter() - t0) / args.n
    a, _ = closed_loop(env, 0.0, args.n)
    b, ms = closed_loop(env, 0.0, args.n, atm_OPD=seq)
    res.append('pre-computed sequence: %.1f ms per frame to generate | open-loop Strehl %.4f (evolving) vs %.4f (replayed), max difference %.1e | %.1f ms per replayed step'
               % (t_gen, a.mean(), b.mean(), np.abs(a - b).max(), ms))
    print('\n' + '\n'.join(res))
