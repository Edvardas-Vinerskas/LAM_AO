"""
pwfs_env_test runs compared: KL mode variance, temporal PSDs of KL modes and Strehl history of the residual of
several runs (integrator, PO4AO original, PO4AO pixels) and of the atmosphere they all saw.

Same idea and plotting style as grd_matlab_telemetry/OOPAO_metric_plotting_bench_telemetry_grd_matlab_1st_stage_tests.py,
with the simulation-only data of pwfs_env_test:
    residual   -> the exact residual OPD of every frame (residual_opd_<tag>.npy, written by pwfs_telemetry.Telemetry)
    atmosphere -> the OPD sequence the runs replayed (generated_atm/atm_OPDs_<tag>.npy, from pwfs_main.atm_gen);
                  frame k of a run's telemetry saw frame k of that file, so the same window is the same turbulence
Both are projected on the KL basis of the environment's DM with functions.mode_calculator_fromOPD (piston removed),
and the KL variance and PSDs come from functions.KL_variance_calculator / tPSD_calculator, in nm^2 through the mode
covariance functions.mode_covariance. The KL basis in metres (DM modes @ M2C on the pupil) is rebuilt from the
'projector_kl' saved in the telemetry file of one run (kl_basis_run) and used for every curve, so the environment
does not need to be built.

The KL modes only hold the part of the OPD the DM can make: the residual rms of the telemetry (whole OPD, fitting
error included) is printed next to the KL total.

Plotting style: simulations are dotted (':'), the atmosphere black; one colour per run.
Figures are saved at save_dpi into save_dir (nothing is shown).

Run from the LAM_AO folder:
    python clauding/pwfs_env_test/metric_plotting/pwfs_metric_plotting.py
"""

import os
os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')   # two OpenMP runtimes in the conda env (torch and numpy): without it, OMP Error #15
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PWFS = os.path.dirname(HERE)                                     # clauding/pwfs_env_test
ROOT = os.path.dirname(os.path.dirname(PWFS))                    # LAM_AO
sys.path.insert(0, ROOT)
sys.path.insert(0, PWFS)

import numpy as np
import matplotlib
matplotlib.use('Agg')  # non-interactive backend: figures are saved to disk instead of shown
import matplotlib.pyplot as plt
from functions import *                    # mode_calculator_fromOPD, mode_covariance, KL_variance_calculator, tPSD_calculator
from pwfs_telemetry import load_telemetry, PHASES

save_dir = os.path.join(HERE, 'figures', '11_24')   # folder where all figures are saved
save_dpi = 200
os.makedirs(save_dir, exist_ok=True)

plot_atm      = True    # atmosphere (the replayed OPD sequence) over the same frames
plot_residual = True    # residual OPD of each run
plot_strehl   = True    # Strehl history of each run (means over blocks of strehl_block frames)
plot_etf      = True    # temporal error transfer functions: residual PSD / atmosphere PSD over the same frames
plot_etf_theory = True  # with the theoretical ETF of each integrator run (gain from its telemetry, leak and frame delay
                        # from parameterFile_pwfs_env_test.py)
plot_wfs_vs_opd = True  # WFS-reconstructed residual against the true residual OPD (optical gain): figures og_*.png.
                        # Builds the environment once, for the DM influence functions
og_pushpull   = True    # also measure the true modal optical gain by push-pull probes around saved residual frames
og_frames     = 5       # residual frames per run (spread over the window) for the push-pull optical gain
og_mode_step  = 4       # probe every og_mode_step-th controlled mode (+ the psd_modes); 2 propagations per mode and frame

KL_frames    = [-8000, None]           # [start, end] frame indices of the window, applied to every run (None: to the end)
                                       # -8000: the last 10 episodes of 800 frames (the last 10 policy episodes of PO4AO)
psd_modes    = [0, 10, 20, 75, 80]     # KL mode indices (0 = tip) to plot PSDs for; titles number the modes from 1
nperseg      = 256                     # Welch segment length (frames) for the PSDs
strehl_block = 800                     # frames per point of the Strehl history (one episode)
atm_path     = None                    # None: the 'atm_path' stored in each telemetry file
kl_basis_run = "PO4AO pixels"          # label of the run whose KL basis is used for every curve (missing: the first run)


# runs to compare: label, telemetry file (relative to clauding/pwfs_env_test), colour, line style
runs = [
    {"label": "integrator g = 0.4", "file": "runs/integrator/telemetry_integrator_g0.4_r0_0.070_V0_3.999_L0_30.000_tboil_0.000.npz", "color": plt.get_cmap("Greens")(0.45), "ls": ":"},
    {"label": "integrator g = 0.5", "file": "runs/integrator/telemetry_integrator_g0.5_r0_0.070_V0_3.999_L0_30.000_tboil_0.000.npz", "color": plt.get_cmap("Greens")(0.65), "ls": ":"},
    {"label": "integrator g = 0.6", "file": "runs/integrator/telemetry_integrator_g0.6_r0_0.070_V0_3.999_L0_30.000_tboil_0.000.npz", "color": plt.get_cmap("Greens")(0.9),  "ls": ":"},
    {"label": "PO4AO",              "file": "runs/11_24/run_1_og/telemetry_po4ao_r0_0.070_V0_3.999_L0_30.000_tboil_0.000.npz",      "color": "tab:blue",  "ls": ":"},
    {"label": "PO4AO pixels",       "file": "runs/11_24/run_1_pix/telemetry_po4ao_pix_r0_0.070_V0_3.999_L0_30.000_tboil_0.000.npz", "color": "tab:red",   "ls": ":"},
]

color_atm = "black"
def sim_shades(cmap_name, n):
    return [plt.get_cmap(cmap_name)(x) for x in np.linspace(0.9, 0.45, max(n, 1))]


# ---------------------------------------------------Load data---------------------------------------------------#
loaded = []
for run in runs:
    path = os.path.join(PWFS, run['file'])
    if not os.path.exists(path):  # run may not exist yet or still be running: skip it
        print(f"missing {path}, skipping {run['label']}")
        continue
    run['tel'], run['opd'] = load_telemetry(path)
    n = int(run['tel']['n_frames'])
    run['start'], run['end'], _ = slice(*KL_frames).indices(n)
    if run['opd'] is None and plot_residual:
        print(f"{run['label']}: no residual OPD saved (save_residual_opd False), KL variance and PSDs skipped")
    phases = run['tel']['phase'][run['start']:run['end']]
    share = ', '.join(f"{name} {100 * np.mean(phases == k):.0f} %" for name, k in PHASES.items() if np.any(phases == k))
    print(f"{run['label']}: {n} frames, window {run['start']}-{run['end']} ({share})")
    loaded.append(run)
runs = loaded
if not runs:
    raise SystemExit('no run to plot')
if len({(r['start'], r['end']) for r in runs}) > 1:
    print('WARNING: the runs do not cover the same frames: their windows see different turbulence')

# KL basis in metres on the pupil (DM modes @ M2C), from the projector saved by the environment (projector_kl = pinv of it).
# ONE basis for every curve: the residual OPDs are exact, so any basis can be used, but per-mode curves can only be
# compared in the same basis (KL modes of equal variance, e.g. the tip/tilt or astigmatism pairs, can come out rotated
# between two builds of the environment, and the basis changes with the parameter file)
ref = next((r for r in runs if r['label'] == kl_basis_run), runs[0])
pupil = ref['tel']['pupil'].astype(bool)
M2P_masked = np.linalg.pinv(ref['tel']['projector_kl'])[pupil.flatten()]     # (n_pupil, n_KL) [m per KL unit]
print(f"KL basis of {ref['label']} used for every curve")
for run in runs:
    if run is not ref and not np.allclose(run['tel']['projector_kl'], ref['tel']['projector_kl']):
        print(f"note: {run['label']} was controlled with another KL basis; its residual is projected on the basis of {ref['label']}")
n_KL = M2P_masked.shape[1]
frequency = float(runs[0]['tel']['frequency'])
# M2P scaled to nm before computing covariance
GG = mode_covariance(M2P_masked * 1e9)   # full covariance: KL_variance_calculator uses the cross terms for the total
GG_diag = np.diag(GG)                    # diagonal only: tPSD_calculator

if plot_residual:
    for run in runs:
        if run['opd'] is None:
            continue
        print(f"projecting the residual of {run['label']} on the KL modes")
        opd = np.asarray(run['opd'][run['start']:run['end']], dtype=np.float64)              # (frames, n_pupil) [m]
        n_zero = int(np.all(opd == 0, axis=1).sum())
        if n_zero:      # a run started again with the same tag rewrites its residual OPD file from frame 0
            print(f"WARNING: {run['label']}: {n_zero} frames of the window have a zero residual OPD: the run is probably "
                  f"still writing its OPD file; skipped")
            continue
        run['modes'] = mode_calculator_fromOPD(opd, np.eye(n_KL), M2P_masked)
        run['var'], run['modes_masked'], run['var_total'] = KL_variance_calculator(run['modes'], GG, [0, None])
        run['rms_window'] = run['tel']['residual_rms_nm'][run['start']:run['end']].mean()
        run['strehl_window'] = run['tel']['strehl'][run['start']:run['end']].mean()

# the atmosphere over every distinct window (the same turbulence when the windows agree)
atms = {}
if plot_atm:
    for run in runs:
        path = atm_path if atm_path is not None else str(run['tel'].get('atm_path', ''))
        if not path:
            print(f"{run['label']}: no atm_path in its telemetry (evolving atmosphere?), set atm_path above")
            continue
        key = (path, run['start'], run['end'])
        run['atm_key'] = key                      # the atmosphere of this run's window (for its ETF)
        if key not in atms:
            print(f"projecting the atmosphere, frames {run['start']}-{run['end']}")
            atm = np.load(path, mmap_mode='r')
            opd = np.asarray(atm[run['start']:run['end']], dtype=np.float64)[:, pupil]            # (frames, n_pupil) [m]
            modes = mode_calculator_fromOPD(opd, np.eye(n_KL), M2P_masked)
            var, masked, total = KL_variance_calculator(modes, GG, [0, None])
            atms[key] = {"label": f"atm (frames {run['start']}-{run['end']})", "var": var, "modes_masked": masked, "var_total": total}
shades_atm = sim_shades("Greys", len(atms))


# ---------------------------------------------------KL mode variance---------------------------------------------------#
plt.figure(figsize=(19, 8))  # wide, to fit the legend on the right
if plot_atm:
    for atm, color in zip(atms.values(), shades_atm if len(atms) > 1 else [color_atm]):
        plt.plot(np.arange(1, len(atm["var"]) + 1), atm["var"], ':', color=color, lw=2.5,     # x = mode number: tip (index 0) at 1 on the log axis
                 label=f"{atm['label']}, σ² = {atm['var_total']:,.0f} nm²")
if plot_residual:
    for run in runs:
        if 'var' not in run:
            continue
        plt.plot(np.arange(1, len(run["var"]) + 1), run["var"], run['ls'], color=run['color'], lw=2.5,
                 label=f"{run['label']}, σ² = {run['var_total']:,.0f} nm², Strehl {run['strehl_window']:.3f}")

plt.title("KL mode variance of the residual OPD", fontsize=30)
plt.yscale("log")
plt.xscale("log")
plt.xlabel("KL mode (1 = tip)", fontsize=24)
plt.ylabel("Temporal residual variance (nm²)", fontsize=24)
plt.xticks(fontsize=20)
plt.yticks(fontsize=20)
plt.grid(True, which='both', alpha=0.5)
plt.minorticks_on()
plt.legend(fontsize=16, loc='upper left', bbox_to_anchor=(1.01, 1))  # outside the axes so it does not cover the curves
plt.tight_layout()
plt.savefig(f"{save_dir}/KL_mode_variance.png", dpi=save_dpi, bbox_inches='tight')
plt.close()


# ---------------------------------------------------Temporal PSD---------------------------------------------------#
# Each curve's legend gives its total error: σ² = the variance of that mode in nm² over the window, the integral of its
# PSD (the third output of tPSD_calculator: a boxcar periodogram over the whole window, = np.var of the mode x GG_diag).
# The plotted PSD is Welch with nperseg-frame segments: each segment loses its mean, so the power slower than one
# segment (below frequency / nperseg = 1.56 Hz) is not in it, and its integral is smaller than σ² (by ~3/4 for the
# atmosphere tip, ~1/3 for the integrator residual tip). Increase nperseg to see lower frequencies.
# The cumulative tPSD (as OOPAO_metric_plotting_bench_telemetry.py, cumulative_trapezoid from 0 to f) is therefore
# integrated from the whole-window boxcar periodogram (functions.welch_method_scipy, the one σ² comes from): it ends
# exactly at σ² and includes the slow part.
from scipy.integrate import cumulative_trapezoid
for mode in psd_modes:
    curves = []        # (modes, line style, colour, label)
    if plot_residual:
        curves += [(run["modes_masked"], run['ls'], run['color'], run['label']) for run in runs if 'modes_masked' in run]
    if plot_atm:
        curves += [(atm["modes_masked"], ':', color, atm['label'])
                   for atm, color in zip(atms.values(), shades_atm if len(atms) > 1 else [color_atm])]
    name = "Tip" if mode == 0 else f"KL mode {mode + 1}"          # numbered from 1, as the variance plot

    for cumulative in [False, True]:
        plt.figure(figsize=(19, 8))
        for modes, ls, color, label in curves:
            f, psd, var = tPSD_calculator(modes, mode, GG_diag, frequency, nperseg=nperseg)
            if cumulative:      # whole-window periodogram, the one var is integrated from
                f, psd = welch_method_scipy(modes[:, mode], frequency, nperseg=len(modes), window='boxcar')
                psd = cumulative_trapezoid(psd * GG_diag[mode], f, initial=0)
            plt.plot(f, psd, ls, color=color, lw=2.5, label=f"{label}, σ² = {var:,.1f} nm²")
        plt.title(f"{name} {'cumulative PSD' if cumulative else 'PSD'} of the residual OPD", fontsize=30)
        plt.xlabel("frequency (Hz)", fontsize=24)
        plt.ylabel("Cumulative PSD (nm²)" if cumulative else "PSD (nm² Hz⁻¹)", fontsize=24)
        plt.yscale("log")
        plt.xscale("log")
        plt.xticks(fontsize=20)
        plt.yticks(fontsize=20)
        plt.grid(True, which='both', alpha=0.5)
        plt.minorticks_on()
        plt.legend(fontsize=16, loc='upper left', bbox_to_anchor=(1.01, 1))
        plt.tight_layout()
        plt.savefig(f"{save_dir}/{'cumulative_tPSD' if cumulative else 'tPSD'}_mode_{mode}.png", dpi=save_dpi, bbox_inches='tight')
        plt.close()


# ---------------------------------------------------temporal Error transfer function---------------------------------------------------#
# tETF(f) = PSD of the residual / PSD of the atmosphere over the same frames (as OOPAO_metric_plotting_bench_telemetry.py).
# Theory for an integrator (env.step: dm_k = leak * dm_{k-1} - gain * rec_{k - frame_delay}, residual = atm - DM):
#     ETF(f) = |1 / (1 + gain z^-d / (1 - leak z^-1))|^2,   z = exp(2 i pi f / frequency), d = frame_delay
# the measured ETF departs from it where the pyramid optical gain differs from the calibration (its effective gain is
# gain x optical gain) and at the lowest frequencies (few Welch segments).
# The PSD ratio is a transfer function only where the residual of a mode comes from the atmosphere of that mode. Where
# the atmosphere PSD has fallen off (high frequencies, steeply for the low orders), the residual is dominated by what
# enters through the measurement instead (aliasing of the turbulence outside the DM space, cross-talk between modes)
# and the ratio rises far above any integrator ETF (an integrator alone overshoots by less than 10).
if plot_etf and plot_atm and plot_residual:
    if plot_etf_theory:
        from parameterFile_pwfs_env_test import initializeParameterFile
        _param = initializeParameterFile()
        leak, frame_delay = _param['leak'], _param['frame_delay']
        print(f"ETF theory with leak {leak} and frame delay {frame_delay} (current parameter file)")
    for mode in psd_modes:
        plt.figure(figsize=(19, 8))
        for run in runs:
            if 'modes_masked' not in run or run.get('atm_key') not in atms:
                continue
            f_res, psd_res, _ = tPSD_calculator(run["modes_masked"], mode, GG_diag, frequency, nperseg=nperseg)
            f_atm, psd_atm, _ = tPSD_calculator(atms[run['atm_key']]["modes_masked"], mode, GG_diag, frequency, nperseg=nperseg)
            plt.plot(f_res[1:], psd_res[1:] / psd_atm[1:], run['ls'], color=run['color'], lw=2.5, label=run['label'])   # [1:]: no f = 0
            if plot_etf_theory and 'gain' in run['tel']:
                g = float(run['tel']['gain'])
                z = np.exp(2j * np.pi * f_res[1:] / frequency)
                etf = np.abs(1 / (1 + g * z ** -frame_delay / (1 - leak * z ** -1))) ** 2
                plt.plot(f_res[1:], etf, '-', color=run['color'], lw=1.2, alpha=0.8, label=f"{run['label']} (theory)")
        plt.axhline(1, color='grey', lw=1)
        plt.title(("Tip tETF" if mode == 0 else f"tETF KL mode {mode + 1}") + " of the residual OPD", fontsize=30)
        plt.xlabel("frequency (Hz)", fontsize=24)
        plt.ylabel("tETF (residual PSD / atm PSD)", fontsize=24)
        plt.yscale("log")
        plt.xscale("log")
        plt.xticks(fontsize=20)
        plt.yticks(fontsize=20)
        plt.grid(True, which='both', alpha=0.5)
        plt.minorticks_on()
        plt.legend(fontsize=16, loc='upper left', bbox_to_anchor=(1.01, 1))
        plt.tight_layout()
        plt.savefig(f"{save_dir}/tETF_mode_{mode}.png", dpi=save_dpi, bbox_inches='tight')
        plt.close()


# ---------------------------------------------------WFS reconstruction vs residual OPD (optical gain)---------------------------------------------------#
# reconstructed_cmd (telemetry) = reconstructor @ pyramid signal of the same propagation as the saved residual OPD, so
# frame k of both describes the same wavefront: the OPD exactly, the reconstruction as the WFS sees it. Both are put in
# the same KL basis (the reconstruction through the DM influence functions, KL = P2M @ dm.modes @ cmd), then:
#     regression slope s_k = sum(rec_k * true_k) / sum(true_k^2)   (temporal means removed)
#     PSD ratio rec / true
# The WFS reading is rec = optical gain x true + aliasing. The slope is the optical gain only if the aliasing is
# uncorrelated with the true residual. In closed loop it is not: the controller drives rec towards zero, so the true
# residual becomes ~ -aliasing / optical gain in the modes it rejects well. Measured on the 2026-11-24 runs: correlation
# aliasing / true residual -0.13 for the integrator g = 0.4, -0.57 for PO4AO (-0.80 on modes 1-10); slope 0.80 and
# 0.43, while the true optical gain was 0.84-0.91 for all runs.
# The true modal optical gain is therefore measured by push-pull (og_pushpull): around a saved residual frame o (flat
# DM, the exact OPD), g_k = [KL_k(WFS(o + e M_k)) - KL_k(WFS(o - e M_k))] / 2e, with e = 10 nm rms of mode k.
# The reconstructor only covers the controlled modes (nModes of the parameter file): the others read ~0.
if plot_wfs_vs_opd and plot_residual:
    from pwfs_env_test import pwfs_env_test
    from OOPAO.runtime import to_numpy
    print("building the environment for the DM influence functions")
    env = pwfs_env_test()
    K_env = np.linalg.pinv(np.asarray(env.projector_kl))[pupil.flatten()]
    cos = np.linalg.svd(np.linalg.qr(K_env)[0].T @ np.linalg.qr(M2P_masked)[0], compute_uv=False)
    if cos.min() < 0.999:
        print(f"WARNING: the DM of the current parameter file does not span the runs' KL space (min cos {cos.min():.3f}): "
              f"the reconstruction comparison is not valid")
    cmd_to_kl = np.linalg.pinv(M2P_masked) @ np.asarray(to_numpy(env.dm.modes))[pupil.flatten()]     # (n_KL, n_act)
    n_ctrl = env.n_modes

    for run in runs:
        if 'modes_masked' not in run:
            continue
        rec = np.asarray(run['tel']['reconstructed_cmd'][run['start']:run['end']], dtype=np.float64)
        run['rec_modes'] = rec @ cmd_to_kl.T
        run['rec_var'], run['rec_masked'], run['rec_var_total'] = KL_variance_calculator(run['rec_modes'], GG, [0, None])
        t = run['modes_masked'] - run['modes_masked'].mean(0)
        r = run['rec_masked'] - run['rec_masked'].mean(0)
        run['og'] = np.sum(r * t, 0) / np.sum(t * t, 0)
        run['og_corr'] = np.sum(r * t, 0) / np.sqrt(np.sum(r * r, 0) * np.sum(t * t, 0))
        c = slice(0, n_ctrl)
        print(f"{run['label']}: WFS/OPD regression slope over the {n_ctrl} controlled modes: median {np.median(run['og'][c]):.2f}, "
              f"correlation median {np.median(run['og_corr'][c]):.2f}; KL variance WFS {run['rec_var_total']:,.0f} nm² "
              f"vs OPD {run['var_total']:,.0f} nm²")

    if og_pushpull:
        P2M_masked = np.linalg.pinv(M2P_masked)

        def wfs_kl(o):
            """flat DM, residual OPD o on the pupil [m] -> KL coefficients of the WFS reconstruction"""
            full = np.zeros(pupil.shape)
            full[pupil] = o
            env.current_opd = full
            env.dm.coefs = 0
            env._propagate()
            _, cmd = env._measure()
            return cmd_to_kl @ cmd.detach().cpu().numpy().astype(np.float64)

        probe = sorted(set(range(0, n_ctrl, og_mode_step)) | {m for m in psd_modes if m < n_ctrl})
        for run in runs:
            if 'og' not in run:
                continue
            print(f"push-pull optical gain of {run['label']} ({og_frames} frames x {len(probe)} modes)")
            frames = np.linspace(run['start'], run['end'] - 1, og_frames).astype(int)
            g = np.zeros((og_frames, len(probe)))
            for i, k in enumerate(frames):
                o = np.asarray(run['opd'][k], dtype=np.float64)
                for j, m in enumerate(probe):
                    e = 10 / np.sqrt(GG_diag[m])                    # 10 nm rms of mode m, in KL units
                    g[i, j] = (wfs_kl(o + e * M2P_masked[:, m])[m] - wfs_kl(o - e * M2P_masked[:, m])[m]) / (2 * e)
            run['og_pp'] = dict(zip(probe, g.mean(0)))
            print(f"   median {np.median(g):.2f}, mode 1 {g[:, 0].mean():.2f}, mode {probe[-1] + 1} {g[:, -1].mean():.2f}, "
                  f"spread over frames {g.std(0).max():.3f}")
    og_runs = [run for run in runs if 'og' in run]

    def finish(title, xlabel, ylabel, path, logy=True):
        plt.title(title, fontsize=30)
        plt.xlabel(xlabel, fontsize=24)
        plt.ylabel(ylabel, fontsize=24)
        plt.xscale("log")
        if logy:
            plt.yscale("log")
        plt.xticks(fontsize=20)
        plt.yticks(fontsize=20)
        plt.grid(True, which='both', alpha=0.5)
        plt.minorticks_on()
        plt.legend(fontsize=16, loc='upper left', bbox_to_anchor=(1.01, 1))
        plt.tight_layout()
        plt.savefig(f"{save_dir}/{path}", dpi=save_dpi, bbox_inches='tight')
        plt.close()

    # modal optical gain (push-pull, markers) and the WFS / OPD regression slope (dotted)
    plt.figure(figsize=(19, 8))
    for run in og_runs:
        x = np.arange(1, len(run['og']) + 1)
        plt.plot(x[:n_ctrl], run['og'][:n_ctrl], run['ls'], color=run['color'], lw=2,
                 label=f"{run['label']}: WFS / OPD regression slope, median {np.median(run['og'][:n_ctrl]):.2f}")
        if 'og_pp' in run:
            m = np.array(list(run['og_pp']))
            v = np.array(list(run['og_pp'].values()))
            plt.plot(m + 1, v, 'D', color=run['color'], ms=8, mec='black', mew=0.5,
                     label=f"{run['label']}: optical gain (push-pull), median {np.median(v):.2f}")
    plt.axhline(1, color='grey', lw=1)
    finish(f"Modal optical gain ({n_ctrl} controlled modes)", "KL mode (1 = tip)",
           "WFS reading / true residual", "og_modal_gain.png", logy=False)

    # KL variance: residual OPD (dotted) and WFS reconstruction (dashed)
    plt.figure(figsize=(19, 8))
    for run in og_runs:
        x = np.arange(1, len(run['var']) + 1)
        plt.plot(x, run['var'], ':', color=run['color'], lw=2.5, label=f"{run['label']} OPD, σ² = {run['var_total']:,.0f} nm²")
        plt.plot(x, run['rec_var'], '--', color=run['color'], lw=1.8, label=f"{run['label']} WFS, σ² = {run['rec_var_total']:,.0f} nm²")
    finish("KL mode variance: residual OPD (:) vs WFS reconstruction (--)", "KL mode (1 = tip)",
           "Temporal residual variance (nm²)", "og_KL_variance.png")

    # temporal PSDs of both, and their ratio
    for mode in psd_modes:
        name = "Tip" if mode == 0 else f"KL mode {mode + 1}"
        plt.figure(figsize=(19, 8))
        for run in og_runs:
            f, p_opd, v_opd = tPSD_calculator(run['modes_masked'], mode, GG_diag, frequency, nperseg=nperseg)
            _, p_rec, v_rec = tPSD_calculator(run['rec_masked'], mode, GG_diag, frequency, nperseg=nperseg)
            plt.plot(f, p_opd, ':', color=run['color'], lw=2.5, label=f"{run['label']} OPD, σ² = {v_opd:,.1f} nm²")
            plt.plot(f, p_rec, '--', color=run['color'], lw=1.8, label=f"{run['label']} WFS, σ² = {v_rec:,.1f} nm²")
        finish(f"{name} PSD: residual OPD (:) vs WFS reconstruction (--)", "frequency (Hz)", "PSD (nm² Hz⁻¹)",
               f"og_tPSD_mode_{mode}.png")

        plt.figure(figsize=(19, 8))
        for run in og_runs:
            f, p_opd, _ = tPSD_calculator(run['modes_masked'], mode, GG_diag, frequency, nperseg=nperseg)
            _, p_rec, _ = tPSD_calculator(run['rec_masked'], mode, GG_diag, frequency, nperseg=nperseg)
            plt.plot(f[1:], p_rec[1:] / p_opd[1:], run['ls'], color=run['color'], lw=2.5, label=run['label'])
            if mode in run.get('og_pp', {}):
                plt.axhline(run['og_pp'][mode] ** 2, color=run['color'], lw=1, alpha=0.7,
                            label=f"{run['label']}: optical gain² (push-pull) = {run['og_pp'][mode] ** 2:.2f}")
        plt.axhline(1, color='grey', lw=1)
        finish(f"{name}: PSD of the WFS reconstruction / PSD of the residual OPD", "frequency (Hz)",
               "PSD ratio (WFS / OPD)", f"og_PSD_ratio_mode_{mode}.png")


# ---------------------------------------------------Strehl history---------------------------------------------------#
if plot_strehl:
    plt.figure(figsize=(19, 8))
    for run in runs:
        strehl = run['tel']['strehl']
        nb = len(strehl) // strehl_block
        blocks = strehl[:nb * strehl_block].reshape(nb, strehl_block).mean(axis=1)
        plt.plot((np.arange(nb) + 0.5) * strehl_block, blocks, run['ls'], color=run['color'], lw=2.5, marker='o', ms=4,
                 label=run['label'])
        if 'warmup_episodes' in run['tel']:           # PO4AO: end of the warm-up
            plt.axvline(int(run['tel']['warmup_episodes']) * int(run['tel']['episode_length']), color=run['color'], alpha=0.4)
    windows = {(r['start'], r['end']) for r in runs}
    for run in runs:      # the KL / PSD window of each run (one grey band when they all agree)
        one = len(windows) == 1
        if one and run is not runs[0]:
            continue
        plt.axvspan(run['start'], run['end'], color='grey' if one else run['color'], alpha=0.15,
                    label='KL / PSD window' if one else f"KL / PSD window, {run['label']}")
    plt.title(f"Strehl at {1e9 * float(runs[0]['tel']['wavelength']):.0f} nm (means over {strehl_block} frames)", fontsize=30)
    plt.xlabel("frame (= frame of the atmosphere sequence)", fontsize=24)
    plt.ylabel("Strehl (Maréchal)", fontsize=24)
    plt.xticks(fontsize=20)
    plt.yticks(fontsize=20)
    plt.grid(True, which='both', alpha=0.5)
    plt.legend(fontsize=16, loc='upper left', bbox_to_anchor=(1.01, 1))
    plt.tight_layout()
    plt.savefig(f"{save_dir}/strehl_history.png", dpi=save_dpi, bbox_inches='tight')
    plt.close()


for atm in atms.values():
    print(f"{atm['label']}: KL variance {atm['var_total']:,.0f} nm²")
for run in runs:
    if 'var_total' in run:
        print(f"{run['label']}: frames {run['start']}-{run['end']}, KL variance {run['var_total']:,.0f} nm² "
              f"({np.sqrt(run['var_total']):.1f} nm rms in the {n_KL} KL modes), whole residual {run['rms_window']:.1f} nm rms, "
              f"Strehl {run['strehl_window']:.3f}")
print(f"figures saved in {save_dir}")
