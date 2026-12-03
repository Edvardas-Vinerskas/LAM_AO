"""The pyramid pixels given to the pixel-space PO4AO: where they come from in OOPAO and how they are normalised.

Where the camera frame comes from (one call of `src ** atm * tel * dm * wfs` in pwfs_env_test):

  1. Pyramid.wfs_measure: the electric field in the pupil, amplitude sqrt(flux) and phase 2 pi OPD / lambda, is
     propagated for each of the nTheta modulation points through the 4-faced pyramid mask (two FFTs) and the
     intensities are summed: wfs.raw_data, the noise-free image of the 4 pupils on the detector, in photons per
     pixel per frame (240 x 240 with the PAPYRUS geometry). It scales with the source flux (magnitude).
  2. wfs * wfs.cam (Detector.integrate and readout): photon noise (Poisson), quantum efficiency, dark current,
     EMCCD amplification noise, readout noise, ADC (bits, full well): wfs.cam.frame, in electrons or ADU. This is
     the "camera frame" used below.
  3. OOPAO's own processing ('fullFrame', Pyramid.signalProcessing): signal_2D = frame / sum(frame[valid]) - ref,
     with ref the same quantity for a flat wavefront measured at calibration. Its pixels are of order 1 / n_valid
     (about 5e-5 for 19,796 valid pixels): this is what the interaction matrix of pwfs_env_test is built on.

The normalisation used here (pixels(), explicit, from the camera frame):

    s(x) = frame(x) / mean(frame[valid])  -  ref(x) / mean(ref[valid])      x in the valid pixels, 0 elsewhere

  * frame / mean(frame[valid]) is the intensity in units of the mean intensity of a valid pixel: lit pupil pixels
    are of order 1, whatever the star brightness, QE or camera gain (they cancel in the ratio).
  * subtracting the flat-wavefront reference leaves the wavefront signal, of order 0.01 to 1 for residuals of tens
    to hundreds of nm; 0 for a flat wavefront.
  * s = n_valid * signal_2D exactly (mean = sum / n_valid), which check_pixels() verifies. The reconstructor and the
    interaction matrix are rescaled by the same factor, so reconstruct(s) is the observation of pwfs_env_test.
  * Not removed: the dark current (it is not subtracted by OOPAO either) and the readout-noise clipping bias of
    the ADC (see OOPAO_NOTES.md). Only 'fullFrame' processing is supported.

Layout: the frame is cut into its 4 quadrants, one pupil image each, and cropped to the box of the valid pixels
(even size): s has shape (4, H, W) (4 x 78 x 78 with the current parameter file).
"""

import numpy as np
import torch

from OOPAO.runtime import to_numpy


class PyramidPixels:
    def __init__(self, env):
        """env: a pwfs_env_test (calibrated). Everything is computed once; pixels() is cheap."""
        wfs = env.wfs
        if wfs.postProcessing[:9] != 'fullFrame':
            raise ValueError("PyramidPixels supports postProcessing='fullFrame' only (got %r)" % wfs.postProcessing)
        self.env, self.wfs, self.device = env, wfs, env.device
        valid = np.asarray(to_numpy(wfs.validSignal)).astype(bool)          # (240, 240) valid camera pixels
        self.n_valid = int(valid.sum())
        self.valid_frame = torch.from_numpy(valid).to(self.device)

        # crop box of the valid pixels inside a quadrant (the same for the 4 pupils), even size
        quadrants = self._quadrants(valid)
        rows, cols = np.nonzero(quadrants.any(axis=0))
        r0, r1, c0, c1 = rows.min(), rows.max() + 1, cols.min(), cols.max() + 1
        r1 += (r1 - r0) % 2
        c1 += (c1 - c0) % 2
        self.box = (r0, r1, c0, c1)
        self.mask = torch.from_numpy(quadrants[:, r0:r1, c0:c1]).to(self.device)       # (4, H, W)
        self.shape = tuple(self.mask.shape)

        # normalised flat-wavefront reference: OOPAO stores ref_frame / sum(ref_frame[valid]); x n_valid -> / mean
        ref = np.asarray(to_numpy(wfs.referenceSignal_2D), dtype=np.float64) * self.n_valid
        self.reference_frame = torch.from_numpy(ref).float().to(self.device)            # (240, 240)

        # order of the pixels in s[mask] -> position in wfs.signal (OOPAO: row-major valid pixels of the frame)
        flat_index = self._quadrants(np.arange(valid.size).reshape(valid.shape))[:, r0:r1, c0:c1][quadrants[:, r0:r1, c0:c1]]
        signal_index = np.flatnonzero(valid)
        pos = np.searchsorted(signal_index, flat_index)
        assert np.array_equal(signal_index[pos], flat_index)

        # reconstructor and interaction matrix in the units of s (= n_valid * OOPAO's signal)
        self.dm_mask = env.mask
        self.recon = torch.from_numpy(env.reconstructor[:, pos] / self.n_valid).float().to(self.device)   # (n_act, n_pix)
        im_act = env.im @ np.linalg.pinv(env.M2C_CL)              # signal per unit DM coefficient
        # measurement o = S(atm) + IM_dm coefs = S(atm) - IM c with c = -coefs the integrated command (see below)
        self.int_mat = torch.from_numpy(im_act[pos] * self.n_valid).float().to(self.device)               # (n_pix, n_act)

    @staticmethod
    def _quadrants(a):
        """(240, 240) frame -> (4, 120, 120): the four pupil images."""
        h, w = a.shape[0] // 2, a.shape[1] // 2
        return np.stack([a[:h, :w], a[:h, w:], a[h:, :w], a[h:, w:]])

    def camera_frame(self):
        """wfs.cam.frame as a float32 torch tensor on the device (NumPy or CuPy underneath)."""
        frame = self.wfs.cam.frame
        if isinstance(frame, np.ndarray):
            return torch.from_numpy(np.ascontiguousarray(frame, dtype=np.float32)).to(self.device)
        return torch.as_tensor(frame, device=self.device).float()

    def pixels(self, frame=None):
        """Normalised pyramid pixels s, (4, H, W), from the current camera frame (or the frame given)."""
        frame = self.camera_frame() if frame is None else frame
        s = frame / frame[self.valid_frame].mean() - self.reference_frame
        s = s * self.valid_frame
        h, w = s.shape[0] // 2, s.shape[1] // 2
        q = torch.stack([s[:h, :w], s[:h, w:], s[h:, :w], s[h:, w:]])
        r0, r1, c0, c1 = self.box
        return q[:, r0:r1, c0:c1]

    __call__ = pixels

    def reconstruct(self, pix):
        """(..., 4, H, W) normalised pixels -> (..., 11, 11) commands on the DM grid (the env's observation)."""
        lead = pix.shape[:-3]
        vec = pix.reshape(-1, *self.shape)[:, self.mask] @ self.recon.T                 # (B, n_act)
        out = torch.zeros((vec.shape[0],) + tuple(self.dm_mask.shape), device=pix.device, dtype=vec.dtype)
        out[:, self.dm_mask] = vec
        return out.reshape(lead + tuple(self.dm_mask.shape))

    def check_pixels(self):
        """Relative difference between pixels() and n_valid * OOPAO's signal_2D on the current frame (should be ~1e-7)."""
        s = self.pixels()
        ref = torch.as_tensor(np.asarray(to_numpy(self.wfs.signal_2D), dtype=np.float32), device=self.device) * self.n_valid
        h, w = ref.shape[0] // 2, ref.shape[1] // 2
        q = torch.stack([ref[:h, :w], ref[:h, w:], ref[h:, :w], ref[h:, w:]])
        r0, r1, c0, c1 = self.box
        q = q[:, r0:r1, c0:c1] * self.mask
        return float((s - q).norm() / q.norm().clamp_min(1e-30))
