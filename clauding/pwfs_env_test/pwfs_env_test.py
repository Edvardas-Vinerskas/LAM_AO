"""
pwfs_env_test: single-stage OOPAO AO environment with a pyramid WFS read through an interaction matrix.

Built from PAPYRIIS_2stage_CNN_RL/OOPAO_PAPYRIIS_env.py (same methods, same observation and action conventions)
with one stage only and the parameters of parameterFile_pwfs_env_test.py:

    sensing        OOPAO Pyramid with the PAPYRUS settings and the OCAM2K camera, 'fullFrame' signals
    reconstruction calibrated interaction matrix on the first 50 KL modes, pseudo-inverse (instead of the CNN)
    DM, source     the 11 x 11 DM (97 actuators) and the H-band source of the OZIRIIS stage, 400 Hz, leak 0.95,
                   loop delay of param['frame_delay'] frames (2)

Interface
    reset(atm_OPD=None, seed=None)   new phase screen from `seed`; returns (observation, info)
    flatten_dm()                     flat DM, measure the current turbulence; returns the observation
    step(action, atm_OPD=None)       action = change of command on the 11 x 11 grid (torch);
                                     dm = leak * dm - (the action of frame_delay - 1 steps ago)
                                     atm_OPD None: the atmosphere evolves (atm.update());
                                     an array (n, 80, 80) of OPD [m]: frame CURRENT_STEPS of it is used instead
    generate_atmosphere(n)           pre-computed OPD sequence (n, 80, 80) from param['seed']
The observation is the reconstructed residual on the 11 x 11 grid (zero outside the 97 valid actuators), in DM
command units, with the sign convention of the original: the integrator is action = gain * observation.

GPU. OOPAO picks its backend once, when it is first imported: OOPAO_BACKEND = 'auto' (the default, set here if
unset) uses CuPy when a GPU is visible and NumPy otherwise; 'cpu' or 'cuda' force it. Set it, and
OOPAO_GPU_RESIDENT=1 if wanted (optical arrays then stay on the GPU between objects), before the first OOPAO import.
The torch device of the observations defaults to cuda when torch sees a GPU and to cpu otherwise. Both
combinations work: the reconstruction runs on the GPU whenever OOPAO does, and the result goes to torch without a
copy when both are on the GPU.

Calibration (as PAPYRUS/compute_papytwin.py and the original env): the pyramid uses a noise-free copy of the
camera for the interaction matrix (push-pull, single_pass=False) and its reference, then the OCAM2K camera for the
loop. The reference stays the noise-free one and the dark current is not subtracted.

Run anywhere: paths are absolute. Run python with KMP_DUPLICATE_LIB_OK=TRUE on this machine (conda OpenMP clash).
"""

import os
os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')   # two OpenMP runtimes in the conda env (torch and numpy): without it, OMP Error #15
import sys

os.environ.setdefault('OOPAO_BACKEND', 'auto')      # must be set before the first OOPAO import

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import gymnasium as gym  # (this environment is not gym compliant, as the original)
import numpy as np
import torch
import tqdm

from OOPAO.Atmosphere import Atmosphere
from OOPAO.DeformableMirror import DeformableMirror
from OOPAO.Detector import Detector
from OOPAO.MisRegistration import MisRegistration
from OOPAO.Pyramid import Pyramid
from OOPAO.Source import Source
from OOPAO.Telescope import Telescope
from OOPAO.calibration.CalibrationVault import CalibrationVault
from OOPAO.runtime import array_backend, backend_of, to_numpy

from parameterFile_pwfs_env_test import initializeParameterFile

xp, OOPAO_GPU = array_backend()

# OOPAO prints "User-Defined OPD are only propagated once in the Atmosphere class." at every propagation of a user
# OPD (atm.update(OPD)), i.e. at every step when an OPD sequence is replayed. It is expected here: _propagate
# re-applies the OPD before each propagation. Only that message of OOPAO.Atmosphere is silenced; every other OOPAO
# warning is still printed. (OOPAO's warning() is a plain print, so the warnings module cannot filter it.)
import OOPAO.Atmosphere as _oopao_atmosphere
_oopao_atmosphere_warning = _oopao_atmosphere.warning


def _atmosphere_warning(message):
    if not str(message).startswith('User-Defined OPD are only propagated once'):
        _oopao_atmosphere_warning(message)


_oopao_atmosphere.warning = _atmosphere_warning


class pwfs_env_test(gym.Env):
    def __init__(self, param=None, device='auto', store_wfs=False):
        """
        param      parameter dictionary; None = parameterFile_pwfs_env_test.initializeParameterFile()
        device     torch device of the observations: 'auto' (cuda if available, else cpu), 'cpu', 'cuda', ...
        store_wfs  also return the pyramid signal and camera frame in INFO at every step (numpy)
        """
        self.param = initializeParameterFile() if param is None else param
        p = self.param
        if device == 'auto':
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.device = torch.device(device)
        self.oopao_gpu = OOPAO_GPU
        self.store_wfs = store_wfs

        self.n_modes = p['nModes']
        self.seed = p['seed']
        self.LEAK = p['leak']
        # frame_delay: a measurement made at frame i reaches the DM, and so the next measurement, at frame
        # i + frame_delay. The action returned for the observation of step k is computed after that step and passed
        # to step k + 1, which already accounts for one frame; the buffer holds the other frame_delay - 1 (as the
        # pwfssignal_buffer of the first stage of OOPAO_PAPYRIIS_env.py: frame_delay - 1 signals).
        self.frame_delay = p['frame_delay']
        assert self.frame_delay >= 1, 'frame_delay must be at least 1 frame'

        #--------------------------------------------------- telescope ---------------------------------------------------#
        # PAPYRUS calibration geometry: the pupil on nSubaperture pixels, padded to the full resolution
        tel_pupil = Telescope(resolution=p['nSubaperture'] * p['nPixelPerSubap'], diameter=p['pupilDiameter'],
                              samplingTime=p['samplingTime'], centralObstruction=p['centralObstruction'])
        pad = (p['resolution'] - tel_pupil.resolution) // 2
        self.tel = Telescope(resolution=p['resolution'], diameter=p['diameter'], samplingTime=p['samplingTime'],
                             pupil=np.pad(tel_pupil.pupil, pad))

        self.src = Source(optBand=p['opticalBand'], magnitude=p['magnitude'])
        self.src.wavelength = p['wavelength']
        self.src * self.tel

        #--------------------------------------------------- DM ---------------------------------------------------#
        # misreg = MisRegistration(np.load(p['misReg_path'], allow_pickle=True).item()) if p.get('misReg_path') else None
        self.dm = DeformableMirror(telescope=self.tel,
                                   nSubap=p['nSubapDM'],
                                   mechCoupling=p['mechanicalCoupling'],
                                   print_dm_properties=False,
                                   pitch=p['pitch'],
                                #    misReg=misreg,
                                   sign=p['dm_sign'])

        #--------------------------------------------------- atmosphere ---------------------------------------------------#
        self.atm = Atmosphere(telescope=self.tel,
                              r0=p['r0'],
                              L0=p['L0'],
                              windSpeed=p['windSpeed'],
                              fractionalR0=p['fractionnalR0'],
                              windDirection=p['windDirection'],
                              altitude=p['altitude'],
                              t_boiling=p['t_boiling'])       # every parameter for atm is set for 500nm

        #--------------------------------------------------- pyramid (PAPYRUS settings) ---------------------------------------------------#
        self.wfs = Pyramid(nSubap=p['pwfs_nSubap'],
                           telescope=self.tel,
                           modulation=p['modulation'],
                           lightRatio=p['lightRatio'],
                           n_pix_separation=p['n_pix_separation'],
                           n_pix_edge=p['n_pix_edge'],
                           psfCentering=p['psfCentering'],
                           postProcessing=p['postProcessing'],
                           userValidSignal=None,
                           user_modulation_path=None)
        if p.get('pwfs_pupils_shift_x') is not None:
            self.wfs.apply_shift_wfs(sx=p['pwfs_pupils_shift_x'], sy=p['pwfs_pupils_shift_y'], units='pixels')

        cam = p['cam']
        detector = dict(nRes=self.wfs.cam.resolution, integrationTime=self.tel.samplingTime, binning=1,
                        psf_sampling=self.wfs.zeroPaddingFactor, gain=cam['gain'])
        # sensor 'CCD' for the calibration camera: an OOPAO Detector with sensor='EMCCD' always draws the Poisson
        # amplification noise at readout, whatever photonNoise and InteractionMatrix(noise='off') say. A noisy
        # interaction matrix shrinks the reconstruction gain (0.84 at magnitude -2.81, 0.33 at magnitude 0).
        self.cam_calibration = Detector(bits=None, FWC=None, QE=1, darkCurrent=0, readoutNoise=0, photonNoise=False,
                                        sensor='CCD', **detector)
        self.cam = Detector(bits=cam['bits'], FWC=cam['FWC'], QE=cam['QE'], darkCurrent=cam['darkCurrent'],
                            readoutNoise=cam['readoutNoise'], photonNoise=cam['photonNoise'], sensor=cam['sensor'],
                            **detector)
        self.wfs.cam = self.cam_calibration

        #--------------------------------------------------- calibration (replaces the CNN) ---------------------------------------------------#
        from OOPAO.calibration.compute_KL_modal_basis import compute_KL_basis
        self.M2C = compute_KL_basis(tel = self.tel, atm = self.atm, dm = self.dm)
        self.M2C_CL = self.M2C[:, :self.n_modes]

        # one stroke for all modes, set so that the median mode has calib_stroke_nm of rms OPD
        self.dm.coefs = self.M2C_CL
        self.src ** self.tel * self.dm
        mode_rms = to_numpy(self.tel.OPD)[self.tel.pupil == 1].std(axis=0)
        self.calib_stroke = float(p['calib_stroke_nm'] * 1e-9 / np.median(mode_rms))
        self.dm.coefs = 0

        self.calib = self._interaction_matrix(self.M2C_CL, self.calib_stroke)
        self.im = np.asarray(to_numpy(self.calib.D))                   # (nSignal, n_modes) signal per unit KL coefficient
        self.calib_M = np.asarray(to_numpy(self.calib.M))              # (n_modes, nSignal) pseudo-inverse
        self.reconstructor = self.M2C_CL @ self.calib_M                # (97, nSignal) signal -> DM commands
        # the reconstruction runs where OOPAO computes: one upload of the matrix to the GPU
        self._reconstructor_xp = xp.asarray(self.reconstructor) if OOPAO_GPU else self.reconstructor

        self.wfs.cam = self.cam                                        # OCAM2K for the loop

        KL_basis_dm = (self.dm.modes @ self.M2C) * np.tile(self.tel.pupil.flatten()[:, None], self.M2C.shape[1])
        self.projector_kl = np.linalg.pinv(KL_basis_dm)

        #--------------------------------------------------- initialisation ---------------------------------------------------#
        mask_reshaped = self.dm.validAct.copy().reshape((p['nActuator'], p['nActuator']))
        self.mask_cpu = mask_reshaped.astype(bool)
        self.mask = torch.from_numpy(self.mask_cpu).to(self.device)
        self.grid_shape = self.mask_cpu.shape
        self._pupil_idx = {np: np.flatnonzero(self.tel.pupil)}
        if OOPAO_GPU:
            self._pupil_idx[xp] = xp.asarray(self._pupil_idx[np])

        self.atm.initializeAtmosphere(telescope=self.tel)
        self.atm.generateNewPhaseScreen(seed=self.seed)
        self.dm.coefs = 0
        self.dm_copy = np.zeros(self.dm.nValidAct)
        self.current_opd = None     # user OPD of the current frame, if one was given (see _propagate)
        self.action_buffer = [torch.zeros(self.grid_shape, device=self.device) for _ in range(self.frame_delay - 1)]
        self.CURRENT_STEPS = 0
        self._propagate()
        self.tel.print_optical_path()

    #--------------------------------------------------- internals ---------------------------------------------------#
    def _interaction_matrix(self, M2C, stroke):
        """Push-pull interaction matrix, as OOPAO's InteractionMatrix(noise='off', single_pass=False,
        nMeasurements=1), written here because that function fails with OOPAO_GPU_RESIDENT=1 (it stores CuPy
        signals into a NumPy array). Light goes source -> telescope -> DM -> WFS, without the atmosphere."""
        self.tel.isPaired = False
        D = np.zeros((self.wfs.nSignal, M2C.shape[1]))
        for i in range(M2C.shape[1]):
            self.dm.coefs = stroke * M2C[:, i]
            self.src ** self.tel * self.dm * self.wfs
            push = np.array(to_numpy(self.wfs.signal))
            self.dm.coefs = -stroke * M2C[:, i]
            self.src ** self.tel * self.dm * self.wfs
            D[:, i] = 0.5 * (push - np.array(to_numpy(self.wfs.signal))) / stroke
        self.dm.coefs = 0
        return CalibrationVault(D, invert=True)

    def _to_torch(self, a):
        """NumPy or CuPy array -> float32 torch tensor on self.device (no copy when both are on the GPU)."""
        if OOPAO_GPU and isinstance(a, xp.ndarray):
            if self.device.type == 'cuda':
                return torch.as_tensor(a, device=self.device).float()
            a = xp.asnumpy(a)
        return torch.from_numpy(np.ascontiguousarray(a)).float().to(self.device)

    def _propagate(self):
        # Atmosphere.update(OPD) holds a user OPD for ONE propagation only, then falls back to its own phase
        # screens: re-apply it, so that every propagation of a frame sees the same turbulence
        if self.current_opd is not None:
            self.atm.update(self.current_opd)
        self.src ** self.atm * self.tel * self.dm * self.wfs

    def _measure(self):
        """Last pyramid measurement -> (observation on the DM grid, the reconstructed commands on the valid actuators)."""
        signal = self.wfs.signal
        R = self._reconstructor_xp
        if OOPAO_GPU and not isinstance(signal, xp.ndarray):
            signal = xp.asarray(signal)
        elif not OOPAO_GPU:
            R = self.reconstructor
        cmd = self._to_torch(R @ signal)
        state = torch.zeros(self.grid_shape, dtype=torch.float32, device=self.device)
        state[self.mask] = cmd
        return state, cmd

    def _strehl(self):
        """Marechal Strehl ratio exp(-var(phase)) over the pupil, at the source wavelength."""
        phase = self.src.phase
        b = backend_of(phase)
        return float(np.exp(-float(b.var(phase.ravel()[self._pupil_idx[b]]))))

    def wfs_frame(self):
        """Current pyramid camera frame (numpy)."""
        return np.array(to_numpy(self.wfs.cam.frame))

    #--------------------------------------------------- public API ---------------------------------------------------#
    def flatten_dm(self):
        self.dm.coefs = 0
        self.dm_copy = np.zeros(self.dm.nValidAct)
        self._propagate()
        next_state, _ = self._measure()
        return next_state

    def reset(self, atm_OPD=None, seed=None):
        # IMPORTANT: Must call this first to seed the random number generator
        super().reset(seed=seed)
        if seed is None:
            seed = np.random.randint(1e9)
        print(f'RESET IS BEING CALLED WITH SEED {seed}')
        self.atm.generateNewPhaseScreen(seed=seed)
        self.current_opd = None if atm_OPD is None else np.asarray(atm_OPD[0], dtype=np.float64)
        self.CURRENT_STEPS = 0
        self.action_buffer = [torch.zeros(self.grid_shape, device=self.device) for _ in range(self.frame_delay - 1)]

        self.dm.coefs = 0
        self.dm_copy = np.zeros(self.dm.nValidAct)
        self._propagate()
        self.atm_opd = np.array(to_numpy(self.atm.OPD))

        next_state, _ = self._measure()
        return next_state, {"KL_modes": self.n_modes}

    @torch.no_grad()
    def step(self, action, atm_OPD=None):
        if atm_OPD is None:
            self.current_opd = None
            self.atm.update()
        else:
            self.current_opd = np.asarray(atm_OPD[self.CURRENT_STEPS], dtype=np.float64)   # also from a float32 memmap

        # frame delay: the action leaves the buffer frame_delay - 1 steps after it entered it
        self.action_buffer.append(action)
        delayed_action = self.action_buffer.pop(0)

        self.dm.coefs = self.LEAK * self.dm_copy - delayed_action[self.mask].detach().cpu().numpy().astype(np.float64)
        self.dm_copy = self.dm.coefs.copy()

        self._propagate()
        next_state, reconstructed_cmd = self._measure()
        self.CURRENT_STEPS += 1

        INFO = {
            "strehl": self._strehl(),
            "telescope_pupil": self.tel.pupil,
            "dm_commands": self.dm.coefs.copy(),
            "reconstructed_cmd": reconstructed_cmd,
            "src_opd": np.array(to_numpy(self.src.OPD_no_pupil)),
            "projector_kl": self.projector_kl,
        }
        if self.store_wfs:
            INFO["wfs_signal"] = np.array(to_numpy(self.wfs.signal))
            INFO["wfs_frame"] = self.wfs_frame()
        return next_state, INFO

    def generate_atmosphere(self, nLoop=1000, out=None):
        """Pre-computed OPD sequence (nLoop, resolution, resolution) [m] of the atmosphere, from self.seed.

        It costs the same atm.update() per frame as a live run, but only once: the sequence can then be replayed
        by step(action, atm_OPD) at ~0.2 ms per frame for any number of runs, and every run sees the same
        turbulence. Memory: 51 MB per 1000 frames in float64, 26 MB in float32 (80 x 80).

        out: an array (nLoop, resolution, resolution) to fill instead of a new float64 one, e.g. a float32
             np.lib.format.open_memmap for sequences that do not fit in memory (pwfs_main.atm_gen).
        """
        self.atm.initializeAtmosphere(telescope=self.tel)
        self.atm.generateNewPhaseScreen(seed=self.seed)
        self.src ** self.atm * self.tel
        if out is None:
            out = np.zeros((nLoop,) + self.tel.pupil.shape)
        for i in tqdm.tqdm(range(nLoop), desc="Generate atmosphere"):
            self.atm.update()                       # moves the layers; atm.OPD is refreshed by the propagation
            self.src ** self.atm * self.tel
            out[i] = to_numpy(self.atm.OPD)
        self.current_opd = None
        self._propagate()
        return out