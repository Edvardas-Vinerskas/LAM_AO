"""Check of the pyramid pixel normalisation (pyramid_pixels.PyramidPixels) for sources of different brightness.

    python clauding/pwfs_env_test/check_pixels.py

One residual wavefront (an atmosphere frame scaled to ~100 nm rms, flat DM) is measured at several magnitudes,
with the noise-free calibration camera and with a noisy camera (photon noise + readout noise). For each case:
photons per valid pixel (wfs.raw_data), the normalised intensity frame / mean(frame[valid]) on the lit pixels
(should be ~1 at every brightness), the rms of the signal s (should not depend on brightness), the difference to
the brightest noise-free s (0 without noise; photon noise growing as the star gets fainter), the agreement of
pixels() with OOPAO's signal_2D x n_valid, and reconstruct(s) against the observation of pwfs_env_test.
"""

import os
os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')   # two OpenMP runtimes in the conda env (torch and numpy): without it, OMP Error #15
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from pwfs_env_test import pwfs_env_test
from pyramid_pixels import PyramidPixels
from OOPAO.Detector import Detector
from OOPAO.runtime import to_numpy

env = pwfs_env_test()
pp = PyramidPixels(env)
p = env.tel.pupil == 1

# one residual-like wavefront: an atmosphere frame scaled to 100 nm rms
opd = env.generate_atmosphere(nLoop=1)[0]
opd = opd * 100e-9 / opd[p].std()
seq = opd[None]
env.reset(seq, seed=env.seed)

noisy = Detector(nRes=env.wfs.cam.resolution, integrationTime=env.tel.samplingTime, bits=None, FWC=None, gain=1,
                 sensor='CCD', QE=0.9, binning=1, psf_sampling=env.wfs.zeroPaddingFactor, darkCurrent=0,
                 readoutNoise=1, photonNoise=True)
cams = {'noise-free': env.cam_calibration, 'photon + 1 e- readout noise': noisy}
magnitudes = [-4, 0, 4, 8]
rows, ref_s = [], None
print_mag = env.src.magnitude
for cam_name, cam in cams.items():
    env.wfs.cam = cam
    for mag in magnitudes:
        env.src.magnitude = mag
        env.dm.coefs = 0
        env._propagate()
        s = pp()
        if ref_s is None:
            ref_s = s.clone()
        raw = np.asarray(to_numpy(env.wfs.raw_data))
        frame = pp.camera_frame()
        lit = pp.valid_frame & (frame > 0)
        norm_int = (frame / frame[pp.valid_frame].mean())[pp.valid_frame]
        state, _ = env._measure()
        rec = pp.reconstruct(s)
        rows.append('%-28s mag %3d | %9.3g photons/valid px | frame/mean on valid px: mean %.3f, median %.3f | s rms %.3f, max %.2f | '
                    'diff to bright noise-free %.3f | pixels() vs OOPAO x n_valid %.1e | reconstruct vs env obs %.1e'
                    % (cam_name, mag, raw[np.asarray(to_numpy(env.wfs.validSignal)).astype(bool)].mean(),
                       float(norm_int.mean()), float(norm_int.median()), float(s[pp.mask].std()), float(s.abs().max()),
                       float((s - ref_s)[pp.mask].norm() / ref_s[pp.mask].norm()), pp.check_pixels(),
                       float((rec[env.mask] - state[env.mask]).norm() / state[env.mask].norm())))
env.wfs.cam = env.cam
env.src.magnitude = print_mag
print('\nRESULTS  (pixel input %s, %d valid pixels)\n' % (pp.shape, pp.n_valid) + '\n'.join(rows))
