# How PO4AO works: working notes

Notes on the PO4AO code as it runs in `clauding/pwfs_env_test/po4ao_pwfs_env_test.py` (read on 2026-11-24). The
algorithm, functions and schedule are those of `PAPYRIIS_2stage_CNN_RL/PAPYRIIS_2_CNN_RL.py` (Jalo Nousiainen's
code); the other copies in the repository (`po4ao_PAPYRUS/`, `po4ao_RAMA_gui/`, ...) share the structure but have
diverged. `parameterFile_pwfs_env_test.py` and `po4ao_config_pwfs_env_test.py` are edited by hand between runs:
re-read them before quoting a value. The values below are those of 2026-11-24.

## Files

| File | Role |
| --- | --- |
| `po4ao_pwfs_env_test.py` | Run script: `train_dynamics`, `train_policy`, `run_episode_warmup`, `run_episode_policy`, `loss_fn`, `main()` |
| `po4ao_models_pwfs_env_test.py` | `ConvDynamicsFast`, `EnsembleDynamicsFast` (5 models), `ConvPolicyFastFast`. The other classes are unused |
| `po4ao_util_pwfs_env_test.py` | `EfficientExperienceReplay`, `ReplaySample`, `SharedAdam(W)` (unused: plain `AdamW` is used) |
| `po4ao_config_pwfs_env_test.py` | The `config` dict |
| `pwfs_env_test.py` | OOPAO environment (see `OOPAO_NOTES.md` for OOPAO itself) |
| `pwfs_telemetry.py` | Per-frame telemetry, residual OPD of every frame on the pupil (float32 memmap) |
| `pwfs_main.py` | `atm_gen` (pre-computed OPD sequence), `run_integrator` (reference runs) |

## The environment as PO4AO sees it

- **Observation** `o_t`: an 11 x 11 float32 torch image, zero outside the 97 valid actuators. Inside it is
  `R @ wfs.signal` with `R = M2C[:, :nModes] @ pinv(D)`: the pyramid measurement reconstructed as DM commands on
  the first `nModes` KL modes (80). It is the **closed-loop residual** (not pseudo open loop), in DM command units
  (`dm_sign = -1e-5`: one unit is 10 um at an influence-function peak).
- **Action** `a_t`: an 11 x 11 image, a command **increment**. The env applies
  `dm = leak * dm - a_(t - (frame_delay - 1))` on the valid actuators (`leak = 0.99` from the parameter file;
  `config['integrator']['leak']` is not used). With this sign the integrator is `a = gain * o`.
- **Delay**: `frame_delay = 2`. The env keeps `frame_delay - 1 = 1` action in a buffer, so the action computed from
  the observation of step k changes the DM at step k + 2 and first shows in the observation of step k + 2.
- **Turbulence**: `atm.update()` at every step (frozen flow, 5 layers, `r0 = 7 cm`, 400 Hz), or frame
  `CURRENT_STEPS` of a pre-computed OPD sequence (`config['environment']['atm_path']`).
- `flatten_dm()`: DM to zero, measure the current turbulence, return the observation. It does not advance the
  atmosphere nor clear the action buffer.
- KL basis: `compute_KL_basis` gives `M2C` of shape **97 x 91** (piston removed, truncated by its `lim = 1e-3`),
  not 96. The DM actuators are spaced `D / nSubap = 1.6 / 10 = 0.16 m`, but the influence functions use
  `pitch = 0.11 m`, so the neighbour coupling is about 0.35^((0.16/0.11)^2) = 0.11, not 0.35.

## Run schedule (`main`)

| Phase | What happens | Default size |
| --- | --- | --- |
| Warm-up episodes | Integrator (`gain` 0.3) + exploration noise, each episode starts from `flatten_dm()`; data to `replay` and `replay_warmup` | 20 x 800 frames |
| Pre-training | `dynamics_grad_steps_warmup` dynamics steps, then `policy_grad_steps_warmup` policy steps, on `replay_warmup` only, with their own `AdamW` | 300 + 300 |
| Policy episodes | `policy_copy` acts, no exploration noise (`sigma` is passed but not used); data to `replay`. After each episode, `dynamics_grad_steps` + `policy_grad_steps` with new `AdamW` instances, then `policy_copy` gets the weights | 50 x 800 frames, 10 + 10 steps |

- Training is **sequential** between episodes; the simulated atmosphere does not move during training. The
  `torch.multiprocessing` queues and `training_thread` are created but unused.
- The episodes are not separated by resets: the policy episodes run continuously from one to the next. The first
  policy episode starts from `flatten_dm()` but with the `past_obs` / `past_act` of the last warm-up episode and
  its pending delayed action (a short transient).
- Exploration noise: `sample_noise = F @ (sigma * sign(randn(97)))`, a random +-sigma vector per actuator projected
  on the KL span. `sigma` starts at `max_sigma` (0.01) and drops by `max_sigma / warmup_episodes` per warm-up
  episode, so it goes from 0.01 to 0.0005 over the warm-up. `if sigma >= min_sigma` is always true.
- `iters * episode_length + warmup_episodes * episode_length = 56,000` frames by default (140 s of loop at 400 Hz).

## Replay buffers

- `EfficientExperienceReplay` stores `(o_t, a_t, o_(t+1))` triplets as 11 x 11 images on the CPU. `replay`
  holds `replay_size = 20` episodes and wraps around (it is already full after the warm-up, so the policy
  episodes overwrite the oldest ones, episode-aligned). `replay_warmup` holds up to 50 episodes (only 20 filled).
- `sample_contiguous(n_history, episode_length, batch)`: `batch` windows of `n_history + 1 = 65` consecutive
  frames, each window inside one episode (random episode, random start).
- Each training step draws from `replay_warmup` with probability `train_warmup_percent = 0.2`, from `replay`
  otherwise. In `train_dynamics` the draw is made per ensemble member, so the 5 models see different batches.

## Inputs and time alignment

For a window `s_0 ... s_n` (`n = n_history = 64`) with actions `a_0 ... a_n`:

| Network | Input channels | Target / output |
| --- | --- | --- |
| Dynamics | `[s_0..s_(n-2), a_0..a_(n-2), s_(n-1), a_(n-1)]`: `2 n_history = 128` | `s_n` (one 11 x 11 image) |
| Policy | `[s_(n-1), s_0..s_(n-2), a_0..a_(n-2)]`: `2 n_history - 1 = 127` | `a_(n-1)` |

- The order of the channels is the same in training and in `run_episode_policy` (`cat([obs, past_obs, past_act])`).
- With `frame_delay = 2`, `a_(n-1)` has no effect on `s_n`: the dynamics must learn a near-zero weight for its
  "current action" channel and take the DM response from `a_(n-2)` in the history. In the policy rollout, the
  action of the last planning step affects no state inside the horizon and is only pushed to zero by the action
  penalty.

## Dynamics model

- `EnsembleDynamicsFast`: 5 independent `ConvDynamicsFast`, each `Conv(128 -> 16, 3x3) - LeakyReLU - Conv(16 -> 16,
  3x3) - LeakyReLU - Conv(16 -> 1, 3x3)`, zero padding, output masked to the valid actuators. The forward
  concatenates the 5 predictions on the channel axis: `(batch, 5, 11, 11)`.
- `linear = True` (config default): no activations, no biases. Each model is then a linear map, a 7 x 7
  shift-invariant kernel over the 128 channels (exactly so away from the edges; zero padding at every layer makes
  the edge behaviour differ from a single 7 x 7 conv), with a 16-channel bottleneck.
- Loss: sum over the 5 models of the mean squared error on the next observation; gradient norm clipped at 0.5;
  `AdamW(lr = 1e-3, weight_decay = 1e-3)`.
- `scaling_factor_up = 1e2` multiplies the input and divides the output; it has no effect on a bias-free linear
  network (it only changes the relative size of the biases in the non-linear one).

## Policy

- `ConvPolicyFastFast`: the same 3-layer conv stack (`127 -> 16 -> 16 -> 1`), output clamped to +-1 in the
  non-linear version, then the valid-actuator values are multiplied by `F = M2C pinv(M2C)` (rank 91: the
  projection on the KL span: it removes the 6 command directions outside the 91 KL modes, piston among them). Values outside the
  valid actuators are not zeroed but the env ignores them.
- Linear version: a 7 x 7 shift-invariant linear filter over 64 past residuals and 63 past actions (an FIR on the
  residuals plus feedback from past actions), then `F`. Each actuator command depends only on actuators within
  +-3 grid points. In Fourier terms (ignoring the edges) it applies one temporal filter per spatial frequency, and
  that filter varies smoothly with the frequency (a 7 x 7 kernel is a trigonometric polynomial of degree 3 in each
  of fx, fy): it cannot give two modes of the same spatial frequency different gains, nor treat the edge
  actuators differently except through the zero padding.

## Policy training (`train_policy`)

1. Sample a window as for the dynamics; start from `s_(n-1)` and its history.
2. For `t` in `planning_horizon = 4` steps: `a = policy([s, past_obs, past_act])`;
   `s' = mean over the 5 models of dynamics([past_obs, past_act, s, a])`; add `loss_fn(s', a)`; roll the history.
3. Backpropagate the summed loss through the rollout into the policy (dynamics weights frozen with
   `requires_grad_(False)` for the step). One `AdamW` step per sample.

`loss_fn(s, a) = mean(s^2) + 0.1 * mean(a^2)`, means over the whole 11 x 11 images (the 24 zero pixels only rescale
both terms). The ensemble mean is used, not a random member, so ensemble disagreement is not penalised. The episode
"reward" printed is `sum(o^2)` over the episode (a cost).

## What limits the number of modes PO4AO can control

**Not the Nyquist frequency of the actuator grid, and not by a factor of two.** The DM has 97 degrees of freedom;
any shape it can make is an exact point of the 97-dimensional command space, so the observation and action images
lose nothing the DM could correct. The highest spatial frequency of the actuator grid, `1 / (2 x 0.16 m)`, is the
DM's own correction cutoff, so "limited by the Nyquist frequency of DM space" and "limited by the DM" say the same
thing. The factor of two in Nyquist applies to frequencies, not to modes: N samples carry N/2 frequencies, each with
a cosine and a sine, so N modes (only the sine at exactly the Nyquist frequency is lost, e.g. the phase-shifted
waffle). Also, the observation is not a point sampling of the wavefront but a least-squares fit of the DM's own
modes to the pyramid signal; what lies above the DM cutoff reaches it as aliasing through the WFS and
reconstructor, as it does for the integrator.

What does limit it in this code:

1. **`nModes` (80) of the 91 KL modes are observed.** Measured on 2026-11-24 (poke each KL mode at 5 % of the
   calibration stroke, no atmosphere, observation projected back on the KL basis):

   | KL modes | Own coefficient in the observation | Norm of the leak into other modes |
   | --- | --- | --- |
   | 1-80 | 1.000 to 1.002 | <= 0.002 |
   | 81-91 | 0.000 | 0.32 to 0.34 |

   Modes 81-91 are invisible as themselves and alias a third of their amplitude into modes 1-80. The policy's `F`
   still lets it command them, the dynamics cannot predict them, and the only thing that keeps them small is the
   action penalty and the DM leak. Their power-weighted spatial frequency is about 0.44 cycles per actuator
   (Nyquist 0.5), against 0.40 for mode 80 and 0.15 for mode 1: the KL basis does reach close to the grid's Nyquist.
2. **Receptive field and shift invariance** of the conv networks (7 x 7 on an 11 x 11 grid, one filter per spatial
   frequency, smooth in frequency; see Policy). Under frozen flow the turbulence moves by `v dt x 2 frames`, about
   3.6 cm for 7 m/s, far less than a 16 cm pitch, so a local kernel is enough for prediction; the constraint is on
   how freely the temporal gain can vary across modes, not on how many modes are reachable.
3. The usual physics: the pyramid's sensitivity and noise per mode, the little turbulent power in the highest
   modes, and the 2-frame delay.

**Aliasing in the observation** (measured 2026-11-24: 6 phase screens, r0 = 7 cm, 790 nm, noise-free camera; the
residual is put in front of the pyramid and `R @ signal` is converted to OPD with the DM influence functions):

| Residual in front of the WFS | Residual rms | Aliasing in the observation, R on 80 modes | R on 91 modes, first 80 kept |
| --- | --- | --- | --- |
| Fitting error only (atmosphere minus its best DM fit) | 74 nm | 17.3 nm | 17.1 nm |
| Atmosphere with KL 1-80 removed (KL 81-91 hold 18.5 nm) | 77 nm | 21.5 nm | 19.7 nm |

For comparison, the open-loop turbulence in KL 1-80 is 733 nm. The pyramid (80 pixels across, 8 times the DM
sampling) measures the frequencies above the DM cutoff, but the least-squares projection on the DM modes folds
about a quarter of their rms into the observation, where it can no longer be told apart from in-band residual.
Reconstructing all 91 KL modes removes only the 81-91 part (about 2 nm). Removing the rest needs a better estimator
built from the full signal: an extended-basis reconstructor (more modes than the DM has) or an MMSE one. Either can
still be projected onto DM space afterwards. Not tested yet.

**DM space or WFS space as input.** For prediction under frozen flow, the frequencies above the DM cutoff carry no
information about the in-band ones: translation is diagonal in Fourier space and the Fourier components of
stationary turbulence are uncorrelated. Only the pupil edges break this, and they matter little at 3.6 cm of
shift per 2 frames. WFS-space input can help through estimation instead:
- removing aliasing (linear; a better reconstructor gives the same gain);
- weighting each pixel by its own noise (linear; a weighted or MMSE reconstructor gives the same gain);
- tracking the pyramid's optical gains, which the out-of-band residual drives, and its non-linearity (needs a
  non-linear network);
- tolerating calibration or registration errors in `R`.
With `linear = True`, only the first two apply, and a reconstructor delivers them more cheaply.

## Quirks and stale text

- The script's docstring says `max_sigma 0.4 -> 0.004` (from removing `OOPAO_scaling_up/down`); the config has 0.01.
- The env docstring says 50 KL modes and leak 0.95; the parameter file has `nModes = 80` and `leak = 0.99`.
- Unused config keys: `integrator.leak`, `integrator.n_modes`, `NN_models.initial_std`, `NN_models.initial_mean`.
  `integrator.integrator = True` makes `run_episode_policy` use `gain * obs` instead of the policy (reference run
  inside the same script).
- `load_warmup_buffer` sets the buffer lengths to `20 * episode_length - 1`, whatever was saved.
- `torch.backends.cuda.matmul.allow_tf32 = False` is left commented as a possible fix for a GPU failure.

## Outputs (in `runs/<date>/<run_name>/`)

`config.txt`, `env_param.txt`, `telemetry_po4ao_<tag>.npz` + `residual_opd_po4ao_<tag>.npy` (rewritten after every
episode; `phase` 0 warm-up, 1 policy, 2 integrator; read with `pwfs_telemetry.load_telemetry`),
`dynamics_loss.npy` / `policy_loss.npy` / `warmup_training_loss.png` (pre-training), `*_pretrained.pt`,
`*_final.pt`, warm-up buffers (`states_warmup.pt`, ...), `rewards.pt`. `<tag>` holds r0, V0, L0 and t_boiling.

## Running

    PYTHONPATH="." PYTHONIOENCODING=utf-8 KMP_DUPLICATE_LIB_OK=TRUE \
        .conda/python.exe clauding/pwfs_env_test/po4ao_pwfs_env_test.py --quick < /dev/null

`--quick`: 2 warm-up + 2 policy episodes of 200 frames, `n_history = 16`, batch 8, few gradient steps, no model or
buffer saving, run name `po4ao_quick`. Without it: the configured run.
