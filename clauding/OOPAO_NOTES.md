# How OOPAO works: working notes

Notes for future work in this repository, written from the source of the pip-installed OOPAO in
`LAM_AO/.conda/Lib/site-packages/OOPAO` (read on 2026-11-23) and from what was measured while building
`clauding/pwfs_env_test`. Line numbers drift between versions: check the source before relying on a detail.

## Running it on this machine

- Interpreter: `LAM_AO/.conda/python.exe` (Python 3.12, torch 2.5.1 + CUDA, CuPy 14.2). OOPAO is a pip package,
  no longer a folder of the repository.
- Set `PYTHONIOENCODING=utf-8` (the import banner is not cp1252) and `KMP_DUPLICATE_LIB_OK=TRUE` (two OpenMP
  runtimes in the conda env). Redirect stdin from `/dev/null` from Git Bash, or the banner fails with
  `OSError: [WinError 6]`.
- OOPAO prints a lot (warnings, tqdm bars); filter the output or write results to a file.
- An empty `CUDA_VISIBLE_DEVICES=""` does not reach a Windows process; use `CUDA_VISIBLE_DEVICES=-1` to hide the GPU.

## Backend (GPU or CPU)

`OOPAO/runtime.py` chooses once per process, at the first call (in practice at the first OOPAO import), and
every module binds `xp` then. Set the variables before importing OOPAO.

| Variable | Values | Effect |
| --- | --- | --- |
| `OOPAO_BACKEND` | `auto` (default), `cpu`, `cuda` | `auto`: CuPy if it imports and sees a device, NumPy otherwise. `cuda` raises if no GPU |
| `OOPAO_GPU_RESIDENT` | `0` (default), `1` | `0`: GPU used inside the heavy kernels, public arrays (`src.OPD`, `wfs.signal`, `cam.frame`, `dm.OPD`, `atm.OPD`) come back as NumPy. `1`: they stay CuPy |
| `OOPAO_PRECISION` | `32`, `64` | Float precision; default 64 for a pip install |

- Helpers in `OOPAO.runtime`: `array_backend()` returns `(xp, gpu_flag)`, `to_numpy(a)`, `backend_of(a)`,
  `to_backend(a, np_or_cp)`. Use `to_numpy` on anything read from an OOPAO object if the code must also run resident.
- With residency off, the detector noise is drawn on the CPU (the frame is copied back), and the pyramid FFTs run on the GPU.
- CuPy refuses implicit conversion: `np.asarray(cupy_array)` raises. A CuPy array goes to torch without a copy
  with `torch.as_tensor(a, device='cuda')`.
- `OOPAO.calibration.InteractionMatrix` fails with `OOPAO_GPU_RESIDENT=1` (it writes CuPy signals into a NumPy
  `intMat`). `pwfs_env_test._interaction_matrix` is a resident-safe push-pull replacement. Checked on 2026-11-24
  against `InteractionMatrix(noise='off', single_pass=False)` with residency off: bit-identical D and M with
  `nMeasurements=1` on GPU and CPU, and with `nMeasurements=50` on the GPU; 3e-15 relative difference with
  `nMeasurements=50` on the CPU (batched propagation, rounding only).

## Objects and the propagation operators

The light is a `Source`. Every optical object has `relay(src)`, which appends itself to `src.optical_path` and
modifies the source's OPD. The operators only call these relays.

| Expression | Meaning |
| --- | --- |
| `src * tel` | Couple the source to the telescope (`tel.src = src`). Needed before building a WFS or atmosphere on `tel` |
| `src * obj` | Propagate through `obj` (`obj.relay(src)`), keeping what the source already carries |
| `src ** obj` | Reset the source (OPD, optical path), then propagate through `obj`. `src ** tel` resets to a flat wavefront |
| `src ** atm * tel * dm * wfs` | The usual chain: fresh source, atmosphere OPD, pupil mask, DM shape added, WFS measurement |
| `tel + atm` / `tel - atm` | Pair / unpair (`tel.isPaired`). When paired, `atm.update()` re-propagates `src ** atm * tel` by itself |
| `wfs * cam` | Inside the WFS: integrate `wfs.raw_data` on its detector |

- Units: OPD in metres everywhere (`src.OPD` masked by the pupil, `src.OPD_no_pupil`). `src.phase =
  OPD * 2 * pi / wavelength` at the source wavelength. The Marechal Strehl used in this repository is
  `exp(-var(src.phase[pupil]))`.
- `tel.OPD` is `tel.src.OPD`; `tel.resetOPD()` is deprecated (prints a warning), use `src ** tel`.
- `tel.print_optical_path()` shows what the light went through.

## Telescope

- `Telescope(resolution, diameter, samplingTime, centralObstruction, pupil=None)`. `diameter` is the size of the
  whole grid, not of the pupil when a padded `pupil` is given.
- PAPYRUS pattern (`PAPYRUS/compute_papytwin.py`): the pupil on 76 pixels, padded to 80 (`nSubaperture` 76 +
  `nExtraSubaperture` 4), grid diameter `1.52 * 80 / 76`.
- `tel.pupil` is NumPy bool even on the GPU; setting it resets `tel.pupilReflectivity`.
- `samplingTime` is the loop period: the atmosphere moves by `v * samplingTime` per update, and detectors
  accumulate it to decide when to read out.

## Atmosphere

- `Atmosphere(telescope, r0, L0, windSpeed, fractionalR0, windDirection, altitude, t_boiling=None)`; `r0` at 500 nm.
  `initializeAtmosphere(tel)` builds the layers (it prints and takes seconds); `generateNewPhaseScreen(seed)` redraws them.
- Each layer is an "infinite" phase screen (Assemat et al. 2006). `update()`, per layer:
    1. Boiling, if 0 < `t_boiling` and `exp(-dt / t_boiling)` < 1 - 1e-6: `mapShift = a * mapShift + b * new_screen`,
       with a **new FFT phase screen per layer at every update**. `t_boiling` is in seconds; 0 or None = frozen flow.
    2. Frozen flow: whole-pixel steps add rows by the covariance stencil (`A @ edge + B @ noise`), then a sub-pixel
       cubic translation of the support.
- `atm.OPD` is filled during the propagation (`relay`), not by `update()`: propagate before reading it.
- `atm.update(OPD)` (a user OPD, e.g. a first-stage residual) is used by the **next propagation only**. After that
  the atmosphere falls back to its own layers, which have not moved. `PAPYRIIS_2stage_CNN_RL/OOPAO_PAPYRIIS_env.py`'s
  `flatten_dm()` hits this: it measures the full uncorrected atmosphere. Re-apply the OPD before every
  propagation of the same frame (`pwfs_env_test._propagate`). Every such propagation prints "User-Defined OPD
  are only propagated once in the Atmosphere class."; OOPAO's `warning()` is a plain `print`, so the `warnings`
  module cannot filter it. `pwfs_env_test.py` wraps `OOPAO.Atmosphere.warning` to drop that one message only.
- Measured cost of `update()` on an 80-pixel telescope, 5 layers: about 3 ms without boiling, 28 to 35 ms with
  boiling on all layers (90 % of it the new screens). Propagation `src ** atm * tel`: 0.5 ms. A pre-computed OPD
  through `update(OPD)`: 0.15 ms.

## Deformable mirror

- `DeformableMirror(telescope, nSubap, mechCoupling, pitch, misReg, sign, coordinates, modes, ...)`.
  `dm.coefs` has `nValidAct` entries; a matrix of coefficients (nValidAct x k) gives a cube of k OPDs (this is how
  modal bases are measured: `dm.coefs = M2C; src ** tel * dm; tel.OPD`).
- `dm.OPD = dm.modes @ coefs`, `modes` scaled by `sign` (PAPYRIIS second-stage DM: `sign=-1e-5`; PAPYRUS ALPAO:
  `-1/alpao_unit`). Coefficients may be NumPy or CuPy; on the GPU the modes are uploaded once and cached
  (`reset_gpu_modes()` after editing `dm.modes` in place).
- `dm.validAct`: boolean over the square grid (121 for 11 x 11) or indices, depending on the constructor path.
  The 11 x 11 DM of PAPYRIIS has 97 valid actuators on both a 90-pixel 1.6 m pupil and the 80-pixel PAPYRUS pupil.
- `MisRegistration(dict)` with `rotationAngle`, `shiftX`, `shiftY`, `anamorphosisAngle`, `tangentialScaling`, `radialScaling`.

## Pyramid

- `Pyramid(nSubap, telescope, modulation, lightRatio, postProcessing, psfCentering, n_pix_separation, n_pix_edge,
  userValidSignal, user_modulation_path, ...)`. The telescope must already be coupled to a source.
- Constraints: `tel.resolution / nSubap` even or 1 (90 pixels: nSubap 90, 45, 15, 9, 5, 3); `modulation <
  tel.resolution / 2` (lambda/D at the source wavelength).
- Camera pixels across: `2 * nSubap + n_pix_separation + 2 * n_pix_edge` (PAPYRUS: 160 + 40 + 40 = 240). The FFT
  grid is that times `tel.resolution / nSubap`.
- Modulation points: `nTheta = 4 * ceil(perimeter / 4)`; setting `wfs.modulation` after calibration recomputes the
  reference signal by itself.
- `apply_shift_wfs(sx, sy, units='pixels')`: shifts of the four pupils on the detector (PAPYRUS bench values in the parameter file).
- Valid pixels: `lightRatio = 0` takes every camera pixel (PAPYRUS 'fullFrame': 57,600 signals); otherwise
  pixels above `lightRatio * max` of a frame measured with a large calibration modulation.
- Signals, with `N` a normalisation (OOPAO `Pyramid.signalProcessing`):
    - `'slopesMaps'`: `Sx = (I1 - I2 + I4 - I3) / N`, `Sy = (I1 - I4 + I2 - I3) / N`, `N` = mean of `I1 + I2 + I3 + I4`
      over the valid pixels, minus the reference; `wfs.signal_2D` stacks Sx and Sy.
    - `'fullFrame'`: `frame / N - reference`, `N` = sum over the valid pixels.
    - `*_incidence_flux`, `*_camera_flux`, `*_sum_flux` variants change `N` only.
- The reference (`referenceSignal`, `referenceSignal_2D`) is measured by `wfs_calibration()` at creation, with
  whatever camera is attached then, and is not updated when `wfs.cam` is replaced.
- `wfs_measure` raises if the source wavelength differs from the calibration wavelength.
- Public results after a propagation: `wfs.signal` (valid signals), `wfs.signal_2D`, `wfs.cam.frame`,
  `wfs.raw_data` (noise-free intensity), `wfs.validSignal`, `wfs.nSignal`, `wfs.norma`.
- Measured: PAPYRUS geometry (80 subapertures, modulation 5, 240 x 240 camera) 9 ms per measurement on the laptop
  GPU, 32 ms on the CPU.

## Detector

- `Detector(nRes, integrationTime, bits, FWC, gain, sensor, QE, binning, psf_sampling, darkCurrent, readoutNoise,
  photonNoise, backgroundNoise, backgroundMap)`. Replace a WFS camera with `wfs.cam = Detector(...)`.
- Integration: each `wfs * cam` adds `samplingTime` to `cam._integrated_time` and stores the frame; readout happens
  once `integrationTime` is reached (`integrationTime = samplingTime`: every frame). `None`: every frame.
- Readout order: dark shot noise, saturation at FWC, **EMCCD amplification noise (Poisson)**, binning, readout
  noise (rounded Gaussian), CCD/CMOS gain, ADC (`frame / FWC * (2**bits - 1)`, clipped), dark removal if `backgroundMap`.
  Photon noise and QE come earlier, at integration.
- Traps:
    - `sensor='EMCCD'` draws the Poisson amplification noise at every readout, even with `photonNoise=False`,
      and `InteractionMatrix(noise='off')` does not disable it. Calibrate with `sensor='CCD'`; the original
      PAPYRIIS env switches `pwfs.cam.sensor` to `'CCD'` for this reason. A noisy interaction matrix shrinks the
      reconstruction gain (0.84 at H magnitude -2.81, 0.33 at magnitude 0 in `pwfs_env_test`).
    - The ADC clips at zero (unsigned). With readout noise, the negative values of dark pixels are clipped, which
      biases them positive: in `'fullFrame'` over all 57,600 pixels this raised `N` and gave a reconstruction gain
      of 0.83 with the OCAM2K parameters (1.00 without readout noise or without quantisation). A real camera has a
      bias offset that OOPAO does not model.
    - The EMCCD noise uses the global `np.random`, not the detector's seeded streams.
    - `InteractionMatrix(noise='off')` sets `wfs.cam.photonNoise`, `readoutNoise` and `backgroundNoise` to 0 and
      leaves them there: set the loop camera after the calibration.

## Calibration

- `InteractionMatrix(ngs, tel, dm, wfs, M2C, stroke, nMeasurements, noise, single_pass, ...)`: unpairs the
  atmosphere (`tel.isPaired = False`, `ngs ** tel`), then for each column of `M2C` pushes `+stroke` and pulls
  `-stroke`: `D[:, i] = (s+ - s-) / (2 stroke)`. `single_pass=True` measures the push only (factor 2), which keeps
  the second-order non-linearity of the pyramid in the matrix: use `single_pass=False`.
- Returns a `CalibrationVault`: `.D` the interaction matrix (nSignal x nModes), `.M` its pseudo-inverse (truncated
  by `nTrunc`). Reconstructor to actuator commands: `M2C @ calib.M`; the integrator is
  `dm.coefs -= gain * reconstructor @ wfs.signal`.
- `stroke` is in DM-coefficient units of the `M2C` columns: pick it from the OPD it produces (about 10 nm rms).

## Pitfalls met in this repository, in one place

1. A user OPD given to `atm.update(OPD)` lasts one propagation (`flatten_dm` of the original PAPYRIIS env).
2. `sensor='EMCCD'` is never noise-free; calibrate with `'CCD'`.
3. Unsigned ADC clipping of readout noise biases full-frame normalisation.
4. Boiling with a long `t_boiling` (400 s) costs 90 % of `atm.update()` and decorrelates almost nothing.
5. `InteractionMatrix` breaks with `OOPAO_GPU_RESIDENT=1`.
6. The backend is fixed at the first import: setting `OOPAO_BACKEND` later only prints a warning.
7. The repository's ZWFS classes (`vZWFS/ZWFS.py`, `ZWFS_mine.py`) are NumPy only. With `OOPAO_GPU_RESIDENT=1`,
   `OOPAO_environment_PAPYRIIS` fails at construction (`ZWFS.propagation` mixes CuPy and NumPy). Checked on 2026-12-03:
   it runs end to end with `OOPAO_BACKEND=cuda` and residency off. `vZWFS/ZWFS_v2.py` / `ZWFS2_v2.py` (used by
   `vZWFS/ZWFS_tutorial.py`) are the backend-aware rewrite. With the PAPYRIIS second-stage parameters (90 px,
   `zpf` 50, same camera), they give the same noise-free frames as `ZWFS2_mine` (1e-15). Measured per vZWFS measurement
   with noise: 4.1 ms on the CPU, 5.9 ms on the GPU, 6.3 ms GPU-resident; the old class takes about 5 ms. The arrays are
   too small for the GPU to help.
