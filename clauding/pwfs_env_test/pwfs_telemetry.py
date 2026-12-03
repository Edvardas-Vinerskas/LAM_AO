"""Per-frame telemetry of a pwfs_env_test run, written to disk as the run goes.

Two files per run, in `savedir`:

    residual_opd_<tag>.npy   (n_frames, n_pupil) float32, residual OPD [m] on the pupil pixels, one row per frame.
                             Written through a memory map, so a long run does not have to fit in RAM.
    telemetry_<tag>.npz      per frame: strehl (Marechal, at the source wavelength), residual_rms_nm (piston
                             removed), dm_commands, reconstructed_cmd, episode, phase (0 warm-up, 1 policy,
                             2 integrator); and once: pupil, projector_kl, frequency, wavelength, time, n_frames,
                             the name of the OPD file

Reading back:

    from pwfs_telemetry import load_telemetry
    tel, opd = load_telemetry('.../telemetry_<tag>.npz')     # opd is memory-mapped (n_frames, n_pupil)
    maps = tel['to_maps'](opd[1000:1010])                     # back to (10, 80, 80) maps, NaN outside the pupil
"""

import os

import numpy as np
from numpy.lib.format import open_memmap

PHASES = {'warmup': 0, 'policy': 1, 'integrator': 2}


class Telemetry:
    def __init__(self, savedir, tag, n_frames, env, save_residual_opd=True):
        os.makedirs(savedir, exist_ok=True)
        self.savedir, self.tag, self.n_frames = savedir, tag, n_frames
        self.pupil = np.asarray(env.tel.pupil).astype(bool)
        self.idx = np.flatnonzero(self.pupil)
        self.frequency = 1 / env.tel.samplingTime
        self.wavelength = env.src.wavelength
        self.projector_kl = env.projector_kl
        n_act = env.dm.nValidAct

        self.opd_file = 'residual_opd_%s.npy' % tag if save_residual_opd else None
        self.opd = None
        if save_residual_opd:
            self.opd = open_memmap(os.path.join(savedir, self.opd_file), mode='w+', dtype=np.float32,
                                   shape=(n_frames, self.idx.size))
        self.strehl = np.full(n_frames, np.nan)
        self.residual_rms_nm = np.full(n_frames, np.nan)
        self.dm_commands = np.zeros((n_frames, n_act), dtype=np.float32)
        self.reconstructed_cmd = np.zeros((n_frames, n_act), dtype=np.float32)
        self.episode = np.full(n_frames, -1, dtype=np.int32)
        self.phase = np.full(n_frames, -1, dtype=np.int8)
        self.k = 0

    def record(self, info, episode, phase):
        """Store one frame from the INFO dict returned by pwfs_env_test.step."""
        k = self.k
        if k >= self.n_frames:
            raise IndexError('Telemetry is full (%d frames)' % self.n_frames)
        opd = np.asarray(info['src_opd']).ravel()[self.idx]
        if self.opd is not None:
            self.opd[k] = opd
        self.residual_rms_nm[k] = 1e9 * opd.std()
        self.strehl[k] = info['strehl']
        self.dm_commands[k] = info['dm_commands']
        cmd = info['reconstructed_cmd']
        self.reconstructed_cmd[k] = cmd.detach().cpu().numpy() if hasattr(cmd, 'detach') else cmd
        self.episode[k] = episode
        self.phase[k] = PHASES[phase]
        self.k += 1

    def summary(self, phase=None, last=None):
        """Mean Strehl and residual rms over the recorded frames of one phase (optionally its last `last` frames)."""
        sel = np.arange(self.k)
        if phase is not None:
            sel = sel[self.phase[:self.k] == PHASES[phase]]
        if last is not None:
            sel = sel[-last:]
        if sel.size == 0:
            return 'no frames'
        return 'Strehl %.4f, residual %.1f nm rms (%d frames)' % (self.strehl[sel].mean(), self.residual_rms_nm[sel].mean(), sel.size)

    def save(self, **extra):
        """Write telemetry_<tag>.npz (the frames recorded so far) and flush the OPD file. Can be called repeatedly."""
        n = self.k
        if self.opd is not None:
            self.opd.flush()
        path = os.path.join(self.savedir, 'telemetry_%s.npz' % self.tag)
        np.savez(path,
                 strehl=self.strehl[:n], residual_rms_nm=self.residual_rms_nm[:n],
                 dm_commands=self.dm_commands[:n], reconstructed_cmd=self.reconstructed_cmd[:n],
                 episode=self.episode[:n], phase=self.phase[:n], phase_names=np.array(list(PHASES)),
                 pupil=self.pupil, projector_kl=self.projector_kl, frequency=self.frequency,
                 wavelength=self.wavelength, time=np.arange(n) / self.frequency, n_frames=n,
                 residual_opd_file='' if self.opd_file is None else self.opd_file, **extra)
        return path


def load_telemetry(path):
    """-> (dict of the npz content plus 'to_maps', memory-mapped residual OPD or None)."""
    d = dict(np.load(path, allow_pickle=False))
    opd = None
    name = str(d['residual_opd_file'])
    if name:
        opd = np.load(os.path.join(os.path.dirname(path), name), mmap_mode='r')[:int(d['n_frames'])]
    pupil = d['pupil'].astype(bool)

    def to_maps(rows):
        rows = np.atleast_2d(rows)
        maps = np.full((rows.shape[0],) + pupil.shape, np.nan, dtype=np.float32)
        maps[:, pupil] = rows
        return maps

    d['to_maps'] = to_maps
    return d, opd
