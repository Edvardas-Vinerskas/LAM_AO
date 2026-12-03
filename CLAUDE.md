# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this repository is

Research code from LAM for adaptive optics (AO) on the PAPYRUS bench/telescope: end-to-end simulations built on
OOPAO, model-based reinforcement-learning control (PO4AO), a second stage with a Zernike WFS (OZIRIIS / vZWFS) and
offline analysis of on-sky and bench telemetry. Almost everything is a script run directly, not a library. There
is no test suite, linter or build step.

## Running code

- Interpreter: `.conda/python.exe` (Python 3.12, torch + CUDA, CuPy). OOPAO is the pip package `oopao`, not a
  folder of the repository. Dependencies: `pyproject.toml` / `required_lam.txt`.
- Run from the repository root with the root on `PYTHONPATH`. Scripts import `from functions import *` (root
  `functions.py`), `vZWFS.*`, `PAPYRIIS_2stage_CNN_RL.*`, and some use bare imports that also need
  `PAPYRIIS_2stage_CNN_RL` on the path (e.g. `from Papyrus2ndStage import ...` in `OOPAO_PAPYRIIS_env.py`).
- From Git Bash:

      PYTHONPATH=".;PAPYRIIS_2stage_CNN_RL" PYTHONIOENCODING=utf-8 KMP_DUPLICATE_LIB_OK=TRUE \
          .conda/python.exe path/to/script.py < /dev/null

  `PYTHONIOENCODING` because the OOPAO banner is not cp1252, `KMP_DUPLICATE_LIB_OK` because the conda env has two
  OpenMP runtimes, `< /dev/null` because the banner otherwise fails with `OSError: [WinError 6]`.
- OOPAO backend is chosen once per process from env vars set before the first OOPAO import: `OOPAO_BACKEND`
  (`auto`/`cpu`/`cuda`), `OOPAO_GPU_RESIDENT` (`0`/`1`), `OOPAO_PRECISION` (`32`/`64`). Hide the GPU with
  `CUDA_VISIBLE_DEVICES=-1` (an empty value does not work on Windows).
- **Read `clauding/OOPAO_NOTES.md` before writing or debugging OOPAO code** (operators `src ** atm * tel * dm * wfs`,
  units, GPU residency, calibration, known pitfalls). Add to it when something new about OOPAO is learned.
- Quick checks that exist: `clauding/pwfs_env_test/check_env.py` (single-stage env on GPU/CPU/resident) and
  `clauding/pwfs_env_test/po4ao_pwfs_env_test.py --quick` (PO4AO smoke run). The toy-simulator commands for the PO4AO
  variants are in `clauding/README.md`.
- `PAPYRIIS_2stage_CNN_RL/run_first_stage_fatmoss.sh` is for the Linux machine (`~/ao/bin/python`), not this laptop.

## Architecture

**PO4AO** (model-based RL, adapted from Jalo Nousiainen's code) always has the same layout:
`po4ao_config_*.py` (a `config` dict), `po4ao_models_*.py` (ensemble dynamics + convolutional policy),
`po4ao_util_*.py` (experience replay, shared Adam) and a run script whose `main()` runs the control loop in the main
process and trains in a spawned `torch.multiprocessing` process on shared buffers. This trio was copied, not shared,
into each target, and the copies have diverged:

| Folder | Target |
| --- | --- |
| `po4ao_PAPYRUS/` | PAPYRUS bench, single stage (`po4ao_PAPYRUS_upd.py` is the reference version) |
| `po4ao_PAPYRUS_2nd_stage/`, `po4ao_2_stage_copy_3/` | bench, second stage |
| `po4ao_RAMA_gui/`, `gui_Sylvain/` | RAMA RTC and its Qt control GUI |
| `PAPYRIIS_2stage_CNN_RL/` | simulated two-stage system (the main simulation work) |
| `clauding/` | re-implementation with a shared core (`po4ao_common/`) + four variants + `pwfs_env_test/` |

Edit the copy in the folder being worked on; do not assume a fix in one propagates to the others.

**Environments** wrap OOPAO and expose `step(action)` / `flatten()` (they import gymnasium but are not gym
compliant):
- `PAPYRIIS_2stage_CNN_RL/OOPAO_PAPYRIIS_env.py` (`OOPAO_environment_PAPYRIIS`): first stage = PAPYRUS pyramid twin
  (`PAPYRUS/Papyrus.py`, `compute_papytwin.py`, camera files in `PAPYRUS/parameter_files/`), second stage = OZIRIIS
  ZWFS (`OZIRIIS.py`, `vZWFS/ZWFS2_mine.py`) reconstructed by a CNN (`Papyrus2ndStage.py`, weights `OziNewDM*.pth`).
  Parameters come from `parameterFile_papyriis.py`. `PAPYRIIS_main.py` is the scratch driver (atmosphere
  generation, projection to the first stage, integrator / open-loop runs); `PAPYRIIS_2_CNN_RL.py` runs PO4AO.
- `clauding/pwfs_env_test/`: single-stage PAPYRUS pyramid env with its own `parameterFile_pwfs_env_test.py`; saves
  every frame's residual OPD (float32 memmap) so performance can be judged exactly.
- `po4ao_edw/OOPAO_environment_{PWFS,ZWFS,...}.py`: older single/two-stage envs, still used by the plotting scripts.
- `parameterFile_*.py` files expose `initializeParameterFile()` and are edited by hand between runs (magnitude,
  boiling time, ...); treat them as user configuration.

**Analysis**: `functions.py` holds the shared maths (KL mode projection, `mode_covariance`, tPSD/Welch, KL variance,
PSD fits, DM builders). `ozitelemetry/` (`OZITele` class, ZWFS phase reconstruction and PSDs; its own README in
`ozitelemetry/ozitelemetry/`), `papylib/`, `papyrus_psf/` and `grd_matlab_telemetry/OOPAO_metric_plotting_bench_telemetry*.py`
(on-sky vs simulation comparison: KL variance, tPSD, cumulative PSD, ETF) consume telemetry.

## Reuse existing functions

Before writing a new helper, look for one that already does the job and import it instead of re-implementing it.
This matters most for plotting.
- `functions.py` (root): KL mode projection (`mode_calculator_fromOPD`, `mode_calculator_fromDM`),
  `mode_covariance`, `tPSD_calculator` / `welch_method_scipy`, `KL_variance_calculator`, PSD fits (`fit_psd`,
  `psd_kolmogorov`, `psd_von_karman`), circular averages, DM builders.
- Do not use `plot_functions.py` (either copy, in `PAPYRIIS_2stage_CNN_RL/` or `ozitelemetry/`).
- The environments' own methods (atmosphere generation/projection, interaction matrices, telemetry saving) before
  writing new ones.

If an existing function is close but not quite right, extend it (a new keyword argument with a default that keeps
the old behaviour) rather than writing a near-duplicate.

## Data and run conventions

- Simulation runs land in dated folders, e.g. `PAPYRIIS_2stage_CNN_RL/2026-09-23/<run_name>/<RL_gain>/` with
  `config.txt`, `results_1st_stage_*.npz`, `results_2nd_stage*.npz` and `.pt` model/replay files. Hand-written
  `README.txt` files in run folders describe the run. Folders prefixed `~` are older runs.
- On-sky telemetry is `.npy` dicts (`np.load(..., allow_pickle=True).item()['key']`); simulation output is `.npz`.
- In plotting scripts, simulation variables carry a `_sim` suffix and are drawn dotted (`':'`); on-sky ones are solid
  or dashed. New plots follow the existing `if plot_onsky:` / `if plot_sim:` guards inside the `if RL:` /
  `if integrator:` blocks. Modes are compared in the first-stage KL basis.
- Scripts are scratch-style: flags and paths hard-coded at the top, blocks switched on and off with `'''` strings.
  Leave those blocks in place unless asked to remove them.

## Stale or misleading files

- `.github/workflows/docs.yml` builds a `docs/` folder that no longer exists (inherited from OOPAO).
- `ozitelemetry/README.md` is an old OOPAO README with merge-conflict markers, not documentation of ozitelemetry.
- Twin files are duplicated in `Twins/`, `ozitelemetry/Twins/` and `PAPYRIIS_2stage_CNN_RL/PAPYRUS/`;
  `PAPYRIIS_2stage_CNN_RL/` is the one the simulation imports.
