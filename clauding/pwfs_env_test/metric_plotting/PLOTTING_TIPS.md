# Metric plotting: tips and tricks

Lessons from building `pwfs_metric_plotting.py`, the comparison of integrators, PO4AO and pixel PO4AO on
`pwfs_env_test` (2026-11-24). Most of them also apply to the bench and on-sky scripts in `grd_matlab_telemetry/`,
which use the same functions from `functions.py`.

Examples come from the runs of 2026-11-24: 790 nm, 400 Hz, 40 pyramid subapertures, leak 0.99, 2-frame delay,
80 controlled KL modes out of 91.

## Which data to plot

- **Plot the residual OPD, not the WFS reconstruction.** `residual_opd_<tag>.npy` holds the true residual
  wavefront of every frame. The reconstruction (`reconstructed_cmd`) also contains the optical gain, aliasing and
  cross-talk of the WFS. Use the reconstruction only for what the controller saw, for example the gain fit below.
- **Separate the KL part from the whole residual.** Projecting on the DM's KL modes keeps only what the DM can
  correct. The residual rms in the telemetry also contains the fitting error. Example: PO4AO had 34 nm rms in the KL
  modes against 79 nm rms in total, so about 72 nm was fitting error. Print both.
- **Uncontrolled modes sit at the atmosphere's level.** Modes 81–91 (beyond `nModes` = 80) are not corrected. The
  jump at mode 81 in the KL variance plot is expected.

## KL basis

- **Use one KL basis for every curve.** KL modes of equal variance (the tip/tilt pair, the astigmatism pair, ...)
  can come out rotated between two builds of the environment, and the basis changes with the parameter file. Two runs
  of the same setup had modes with |cos| as low as 0.65. Per-mode curves are only comparable in the same basis. The
  residual OPD is exact, so any basis can be used: pick one (`kl_basis_run`) and project everything on it.
- **The total does not depend on the basis**, as long as the bases span the same DM space. Check with the principal
  angles between them (all cos = 1).
- **The environment does not need to be built.** Every telemetry file stores `projector_kl` = pinv(KL basis on the
  full grid). `M2P = pinv(projector_kl)[pupil]` gives the KL basis in metres. Then call
  `mode_calculator_fromOPD(opd, np.eye(n_KL), M2P)` and `GG = mode_covariance(M2P * 1e9)`.

## Frames and windows

- **Telemetry frame k saw atmosphere frame k** of the replayed `atm_OPDs_*.npy`, because the frame counter is
  reset only by `env.reset`. Equal windows therefore mean the same turbulence.
- **Compare on the same frames.** A 15,000-frame integrator run cannot share the window of the last PO4AO episodes
  (frames 48,000–56,000). In the example, the atmosphere's KL variance differed by 7% between frames 7,000–15,000 and
  48,000–56,000. Run the integrator over the whole sequence (`simulation_length = 56000`).
- **Check what is in the window.** Print the share of warm-up and policy frames, so a window does not mix them.
- **A run started again with the same tag rewrites its OPD file from frame 0.** Plotting while it runs reads a
  half-written file (zero rows). A residual of 92 nm² instead of 5,041 nm² came from this. The script now skips a
  window with all-zero frames.

## Variance and units

- **Units.** `GG = mode_covariance(M2P_nm)` converts KL coefficients to nm². Per-mode variance and PSD use
  `diag(GG)`; the total uses the full `GG`, with its cross terms.
- **`KL_variance_calculator` removes the temporal mean.** A static error is not in its output. The variance printed
  by `mode_calculator_fromOPD` ("Reprojected variance") includes it, so the two can differ.

## Log axes

- **Plot per-mode curves against the mode number, starting at 1.** Against the index 0, 1, 2… the tip (index 0)
  disappears from a log x axis. `psd_modes` stays 0-based, so the titles say `mode + 1`.
- **Drop f = 0 from log-frequency plots and ratios** (`f[1:]`).

## Temporal PSD and cumulative PSD

- **Welch loses everything slower than one segment.** `scipy.signal.welch` removes the mean of each segment
  (`detrend='constant'`), so power below `frequency / nperseg` (1.56 Hz for 256 frames at 400 Hz) is not in the
  PSD.
  - In the example this was about 3/4 of the atmosphere's tip variance and about 1/3 of the integrators' tip residual.
  - Raise `nperseg` to see lower frequencies, at the cost of a noisier PSD.
- **Total error per curve.** `tPSD_calculator` returns σ² as its third output: the integral of a whole-window
  boxcar periodogram, equal to `np.var(mode) * GG_diag`. Put it in the legend, as for the KL variance.
  - Its built-in check compares the boxcar integral with `np.var`, not with the plotted Welch PSD. It does not catch
    the missing slow part.
- **Integrate the cumulative PSD from the whole-window periodogram**
  (`welch_method_scipy(x, fs, nperseg=len(x), window='boxcar')`, then `cumulative_trapezoid`). Integrated from the
  Welch PSD it ends below σ²: 36,000 against 152,367 nm² for the atmosphere tip. The integration smooths the noise of
  the periodogram anyway.
- **Look at the cumulative PSD before trusting a feature of the PSD.** High-frequency aliasing dominated the PSD
  plots above about 30 Hz but added almost nothing to the total.

## Temporal error transfer function (ETF)

- **Definition:** `ETF(f) = PSD(residual) / PSD(atmosphere)`, with both over the same frames. Divide each run by
  the atmosphere of its own window; then runs with different windows can share a plot.
- **Theory for an integrator** with gain g, leak λ and a delay of d frames (from `env.step`:
  `dm_k = λ·dm_{k−1} − g·rec_{k−d}`):

      C(z) = g z^-d / (1 − λ z^-1),   z = exp(2iπ f / frequency)
      ETF  = |1 / (1 + C)|²           (tends to ≈ 0.6–0.7 at the Nyquist frequency for d = 2)
      NTF  = |C / (1 + C)|²           (how a measurement error reaches the residual)

- **The ratio is a transfer function only where the atmosphere dominates the residual**, which means at low
  frequency. At high frequency the low-order atmosphere PSD falls very steeply, and the residual is dominated by
  what enters through the measurement.
  - **Aliasing:** the pyramid sees the turbulence outside the DM's space (75 nm rms of fitting error here) and
    reconstructs 16 nm rms of it into the KL modes.
  - **Cross-talk** between modes.
  - **Example:** the measured ratio reached 10²–10³, while an integrator alone overshoots by at most about 8.
- **How to check aliasing:**
  1. Show the WFS only the out-of-span part of the atmosphere, `o − M2P·pinv(M2P)·o`, with a flat DM, and
     reconstruct it to get the aliased signal.
  2. Predict the residual as `ETF·PSD(atm) + NTF·PSD(alias)`.
  3. For the tip above about 50 Hz this matched the measured integrator residual within 10%.
  4. Check first that an in-span wavefront at small amplitude comes back at 1.0, so the pyramid is in its linear
     range.
  5. Script: `alias_test.py` (session scratchpad of 2026-11-24).
- **Optical gain** changes the effective gain to g × optical gain. It moves the low-frequency part of the ETF: the
  measured integrators sat a little above their theory curves, more at higher gain. It cannot make the residual
  exceed the atmosphere by orders of magnitude.

## Optical gain against what the WFS reports

- **`reconstructed_cmd` and the saved residual OPD describe the same frame**: both come from the same propagation.
  Feeding the saved OPD back to the WFS with a flat DM reproduces the saved reconstruction to 1e-7.
- **Put the reconstruction in KL modes with the DM influence functions**: `KL = pinv(M2P) @ dm.modes[pupil] @ cmd`.
  This needs the environment once.
- **The WFS/OPD regression slope is not the optical gain in closed loop.** The WFS reads
  `rec = optical gain × true + aliasing`. A controller drives `rec` towards zero, so the true residual becomes about
  `−aliasing / optical gain` in the modes it rejects well.
  - Correlation between the aliasing and the true residual: −0.13 for the integrator at g = 0.4, −0.57 for PO4AO
    (−0.80 on modes 1–10).
  - Slopes: 0.80 for the integrator, 0.43 for PO4AO and 0.52 for the pixel version, while the true optical gain was
    0.84–0.91 for every run.
- **Measure the optical gain by push-pull around saved residual frames**:
  `[KL_k(WFS(o + e·M_k)) − KL_k(WFS(o − e·M_k))] / 2e`, with e = 10 nm rms. In the example it fell from 0.91 for tip
  to 0.83 for mode 77, was the same for all controllers, and varied by less than 0.03 between frames.
- **The PSD ratio WFS/OPD is close to the optical gain² at low frequency for an integrator** (0.6–0.8 against 0.83).
  It goes far above 1 at high frequency, where the WFS mostly reads aliasing. For PO4AO it was 0.03–0.1 at low
  frequency: the WFS no longer sees most of PO4AO's true low-order residual, which is largely the aliasing the policy
  has put on the DM. A reward computed from the WFS reconstruction cannot see this.

## Diagnosing a controller from its telemetry

- **Applied action:** from the saved DM commands, `a_k = λ·dm_{k−1} − dm_k`.
- **Effective integrator gain:** fit `a_k = g·rec_{k−lag}` by least squares (`g = Σ a·r / Σ r²`) for lags 0–4 and
  keep the best lag.
  - `R² = 1 − Σ (a − g·r)² / Σ a²`, summed over all actuators and frames of the window: the share of the action
    that a pure integrator explains. No intercept is needed, because the actions average to about zero.
  - On an integrator run this gave g = 0.400 at lag 2 with R² = 1.000, which validates the method.
- **A learned parameter is not an effective gain.** The pixel policy's integrator coefficient γ was 0.64, while the
  fitted gain was 0.81 with R² = 0.37: the network adds its own term. Small weights do not mean a small output.
- **Add the previous actions to the regression** (`a_{k−1}`, `a_{k−2}`) to see how much a policy repeats itself.
  Both PO4AO versions were mostly `a_k ≈ a_{k−1} + small correction` (R² 0.81–0.91, against 0.37–0.47 from the
  residual alone). On top of the environment's integrator, that behaves like a second-order controller.
- **Narrow peaks in a learned controller's PSD: check them episode by episode.** The policy is retrained after
  every episode, so lines can come and go.
  - The 164 and 180 Hz peaks of the original PO4AO came from episodes 61–62 and 69 alone, and never held more than
    2% of the action power.
  - A peak that appears only in the average over several episodes is a property of particular policy versions, not
    of the atmosphere.

## Plot style used

- As in the grd_matlab scripts: simulations dotted (`':'`, lw 2.5), the atmosphere black, the legend outside on the
  right, figure size (19, 8), and fonts 30 / 24 / 20 / 16 for title / labels / ticks / legend.
- One colour per controller. Integrators at several gains use shades of one colour (`Greens`).
- Every figure title states its source ("of the residual OPD"). Every legend entry carries its σ² (and the Strehl
  in the KL variance plot).
- **Strehl history:** means over 800-frame blocks (one episode), a vertical line at the end of each PO4AO warm-up,
  and each run's analysis window shaded.
