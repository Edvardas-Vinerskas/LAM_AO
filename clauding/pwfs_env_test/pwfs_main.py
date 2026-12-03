"""
Atmosphere generation and integrator runs for pwfs_env_test (the single-stage counterpart of
PAPYRIIS_2stage_CNN_RL/PAPYRIIS_main.py: no first stage, so no projection between stages).

    atm_gen(savedir, env, sim_length)               OPD sequence -> atm_OPDs_<tag>.npy (float32) + atm_<tag>.json
    run_integrator(savedir, env, sim_length, gain)  integrator loop on the evolving atmosphere, or replaying a sequence
                                                    -> residual_opd_integrator_g<gain>_<tag>.npy + telemetry_....npz

Every frame's residual OPD is saved (pupil pixels, float32): see pwfs_telemetry.py for the file layout and for
load_telemetry. Edit the settings at the bottom and run, from anywhere:

    python clauding/pwfs_env_test/pwfs_main.py
"""

import json
import os
os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')   # two OpenMP runtimes in the conda env (torch and numpy): without it, OMP Error #15
import sys
import time

import numpy as np
from numpy.lib.format import open_memmap

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from pwfs_env_test import pwfs_env_test          # sets OOPAO_BACKEND=auto if unset (GPU when available)
from pwfs_telemetry import Telemetry


def name_tag(env):
    return f"r0_{env.atm.r0:.3f}_V0_{env.atm.V0:.3f}_L0_{env.atm.L0:.3f}_tboil_{env.atm.t_boiling[0]:.3f}"


#----------------------------------------------------Generate the atmosphere#----------------------------------------------------
def atm_gen(savedir, env, sim_length):
    """Write the OPD sequence [m] as float32 .npy (memory-mapped while written and when read back) and its parameters."""
    os.makedirs(savedir, exist_ok=True)
    tag = name_tag(env)
    path = os.path.join(savedir, f"atm_OPDs_{tag}.npy")
    print(f"atm: {tag}, {sim_length} frames -> {path}")
    out = open_memmap(path, mode='w+', dtype=np.float32, shape=(sim_length,) + env.tel.pupil.shape)
    env.generate_atmosphere(nLoop=sim_length, out=out)
    out.flush()
    meta = dict(r0=env.atm.r0, L0=env.atm.L0, V0=env.atm.V0,
                windSpeed=list(map(float, env.atm.windSpeed)), fractionalR0=list(map(float, env.atm.fractionalR0)),
                windDirection=list(map(float, env.atm.windDirection)), altitude=list(map(float, env.atm.altitude)),
                t_boiling=list(map(float, env.atm.t_boiling)), seed=env.seed, samplingTime=env.tel.samplingTime,
                resolution=env.tel.resolution, diameter=env.tel.D, n_frames=sim_length)
    with open(os.path.join(savedir, f"atm_{tag}.json"), 'w') as f:
        json.dump({k: float(v) if np.isscalar(v) else v for k, v in meta.items()}, f, indent=1)
    return path


def load_atm(path):
    """Memory-mapped OPD sequence written by atm_gen."""
    return np.load(path, mmap_mode='r')


#----------------------------------------------------Integrator#----------------------------------------------------
def run_integrator(savedir, env, sim_length, gain, atm_path=None, save_residual_opd=True):
    """Closed loop with action = gain * observation (gain 0 = open loop). atm_path None: the atmosphere evolves in
    the environment; a path from atm_gen: that sequence is replayed (it must hold sim_length frames)."""
    atm = None
    if atm_path is not None:
        atm = load_atm(atm_path)
        if atm.shape[0] < sim_length:
            raise ValueError(f'{atm_path} holds {atm.shape[0]} frames, {sim_length} requested')
    tag = f"integrator_g{gain:g}_{name_tag(env)}"
    telemetry = Telemetry(savedir, tag, sim_length, env, save_residual_opd)

    obs, _ = env.reset(atm, seed=env.seed)
    t_start = time.perf_counter()
    for t in range(sim_length):
        action = gain * obs.unsqueeze(0).unsqueeze(0)
        next_obs, info = env.step(action.squeeze(), atm)
        telemetry.record(info, episode=0, phase='integrator')
        if t % 100 == 0:
            print(f"iteration {t}, strehl ratio {info['strehl']:.4f}, {time.perf_counter() - t_start:.1f} s")
        obs = next_obs

    path = telemetry.save(gain=gain, atm_path='' if atm_path is None else atm_path)
    print(f"integrator gain {gain}: {telemetry.summary(last=sim_length // 2)} over the last half -> {path}")
    return telemetry


#TODO checklist before running everytime (parameterFile_pwfs_env_test.py):
    #r_0
    #V_0
    #boiling phi(t+dt) = alpha * phi(t) + sqrt(1 - alpha**2) * phi_noise
        #alpha = exp(-dt / t_boiling)
    #wavelength / magnitude
    #camera noise


if __name__ == '__main__':
    env = pwfs_env_test()
    savedir_atm = os.path.join(HERE, 'generated_atm')
    savedir_int = os.path.join(HERE, 'runs', 'integrator')
    simulation_length = 15000 # 56000 70 eps @ 400Hz
    gain = 0.6

    # atm_path = atm_gen(savedir=savedir_atm, env=env, sim_length=simulation_length)
    atm_path = "C:/Users/evinerskas/PycharmProjects/LAM_AO/clauding/pwfs_env_test/generated_atm/atm_OPDs_r0_0.070_V0_3.999_L0_30.000_tboil_0.000.npy"
    run_integrator(savedir=savedir_int, env=env, sim_length=simulation_length, gain=gain, atm_path=atm_path)
