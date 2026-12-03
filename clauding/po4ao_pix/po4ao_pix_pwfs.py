"""
PO4AO in pyramid pixel space on pwfs_env_test, written in the same way as the original PO4AO
(PAPYRIIS_2stage_CNN_RL/PAPYRIIS_2_CNN_RL.py and its copy clauding/pwfs_env_test/po4ao_pwfs_env_test.py): the same
functions (sample_noise, train_dynamics, train_policy, run_episode_warmup, run_episode_policy, loss_fn, main), the
same training schedule and the same telemetry.

What is different from the DM-space original, and why:

  * The observation is the pyramid image, not its reconstruction: obs = pixels(), (4, H, W), the 4 pupil images
    normalised so that a lit pixel is of order 1 (clauding/pwfs_env_test/pyramid_pixels.py explains where the
    camera frame comes from in OOPAO and how it is normalised). The warm-up integrator still acts on the
    reconstructed residual, the observation of pwfs_env_test (state).
  * The networks take the history as separate tensors instead of one stack of channels, because the images
    (H x W) and the actions (11 x 11) do not have the same size:
        dynamics(obs_hist (B, n, 4, H, W), act_hist (B, n, 11, 11), cmd_hist (B, n, 11, 11)) -> next image
        policy(obs_hist (B, n, 4, H, W), act_prev (B, n-1, 11, 11), cmd_prev (B, n-1, 11, 11)) -> action
    obs_hist runs from the oldest to the newest frame.
  * The integrated command c_t = leak * c_{t-1} + a_t is kept and stored in the replay buffer: the pixel dynamics
    takes the DM part of the image from the calibrated interaction matrix (with a learned optical gain and delay)
    and learns only how the open-loop image evolves (po4ao_models_pix.PixDynamics; a dynamics network trained on
    pixel error alone learned a third to a half of the response to an action, and the policy diverged).
  * The policy starts as the integrator on the reconstructed newest image plus a network that starts at zero
    (po4ao_models_pix.PixPolicy).
  * loss_fn reads the predicted image after reconstruction to the DM grid, so the planning loss is the same
    quantity as in DM space: state^2 + penalty * action^2.

    python clauding/po4ao_pix/po4ao_pix_pwfs.py            # the configured run (po4ao_config_pix_pwfs.py)
    python clauding/po4ao_pix/po4ao_pix_pwfs.py --quick    # 2 + 2 short episodes, to check that it runs
"""

#TODO look into optical gain and delay estimations by the model and potentially delete? or upgrade?

import os
os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')   # two OpenMP runtimes in the conda env (torch and numpy): without it, OMP Error #15
import sys
HERE = os.path.dirname(os.path.abspath(__file__))
PWFS = os.path.join(HERE, '..', 'pwfs_env_test')
sys.path.insert(0, os.path.join(HERE, '..'))
sys.path.insert(0, PWFS)
sys.path.insert(0, HERE)

import torch

from pwfs_env_test import pwfs_env_test        # sets OOPAO_BACKEND=auto if unset (GPU when available)
from pwfs_telemetry import Telemetry
from pyramid_pixels import PyramidPixels
from torch import optim
import numpy as np
import time
import datetime
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


from po4ao_config_pix_pwfs import config
if '--quick' in sys.argv:          # smoke test: same code path, tiny run
    config['RL'].update({'iterations': 2, 'episode_length': 200, 'warmup_episodes': 2})
    config['training'].update({'dynamics_grad_steps': 2, 'policy_grad_steps': 2,
                               'dynamics_grad_steps_warmup': 5, 'policy_grad_steps_warmup': 5})
    config['NN_models']['training_batch'] = 4
    config['save_and_load'].update({'save_models_pretrained': False, 'save_warmup_buffer': False})
    config['saving']['run_name'] = 'po4ao_pix_quick'
from po4ao_models_pix import PixDynamics, PixPolicy, EnsembleDynamicsPix
from po4ao_util_pix_pwfs import PixExperienceReplay



iters                = config['RL']['iterations']
episode_length       = config['RL']['episode_length']
initial_sigma        = config['RL']['max_sigma']
min_sigma            = config['RL']['min_sigma']
warmup_episodes      = config['RL']['warmup_episodes']
loss_penalty         = config['RL']['loss_function_penalty']

n_history            = config['MDP']['n_history']
planning_horizon     = config['MDP']['planning_horizon']
data_shape           = config['MDP']['data_shape']


gain                 = config['integrator']['gain']
integrator           = config['integrator']['integrator']

replay_size          = config['replay_buffers']['replay_size']
warmup_memory        = config['replay_buffers']['warmup_memory']
train_warmup_percent = config['replay_buffers']['train_warmup_percent']

batch_size           = config['NN_models']['training_batch']

device = config['environment']['torch_device']
if device == 'auto':
    device = "cuda" if torch.cuda.is_available() else "cpu"

device0              = device
device1              = device

# set from the environment in main()
sample_shape = 97       # number of valid actuators
leak         = 0.99     # leak of the environment's integrator, used for the integrated command c
pixels       = None     # PyramidPixels: camera frame -> normalised pyramid pixels, and their reconstruction



@torch.no_grad()
def sample_noise(sigma, flt, xvalid, yvalid):
    action_vec = torch.matmul(flt, sigma * torch.sign(torch.randn((sample_shape,)).to(device0)))
    action_im = torch.zeros((data_shape, data_shape)).to(device0).float()
    action_im[xvalid, yvalid] = action_vec
    return action_im



def unfold(sample):
    """A replay sample of batch_size windows of n_history + 1 frames -> the tensors the networks take.

    :return obs_hist:  (batch_size, n_history, 4, H, W)   images of the window, oldest first (the last one is the state)
    :return act_hist:  (batch_size, n_history, 11, 11)    actions taken after each of these images
    :return cmd_hist:  (batch_size, n_history, 11, 11)    integrated commands after each action
    :return next_obs:  (batch_size, 4, H, W)              the image that followed the last one
    """
    states = sample.state()
    states = states.view(batch_size, n_history + 1, *states.shape[1:])
    actions = sample.action().view(batch_size, n_history + 1, data_shape, data_shape)
    cmds = sample.cmd().view(batch_size, n_history + 1, data_shape, data_shape)
    return states[:, :-1], actions[:, :-1], cmds[:, :-1], states[:, -1]


def train_dynamics(dynamics: EnsembleDynamicsPix, optimizer, replay: PixExperienceReplay,
                   replay_warmup: PixExperienceReplay, dyn_iters=5):
    """
    train_dynamics trains the dynamics model. It samples from the replay buffers (warm-up and new data),
    forms the state variable by adding the past telemetry data, makes predictions and back-propagates
    the loss value to optimize the dynamics model parameters.

    :param dynamics:      the dynamics model to be optimized
    :param optimizer:     optimizer for the gradient decent
    :param replay:        new data
    :param replay_warmup: warm-up data
    :prama dyn_iter:      number of gradient steps in training
    :return loss:         loss on the last forward pass
    """

    dynamics.train()
    dynamics_loss = []
    for i in range(dyn_iters):
        optimizer.zero_grad()

        loss = 0

        for bs_model in dynamics.models:
            if torch.rand(1) > train_warmup_percent:
                sample = replay.sample_contiguous(n_history, episode_length, batch_size).to(device1)
            else:
                sample = replay_warmup.sample_contiguous(n_history, episode_length, batch_size).to(device1)

            obs_hist, act_hist, cmd_hist, next_states = unfold(sample)

            pred = bs_model(obs_hist, act_hist, cmd_hist)                                  #shape (batch_size, 4, H, W)

            assert pred.shape == next_states.shape
            # pixel MSE + recon_weight * MSE after reconstruction to the DM grid (PixDynamics.prediction_loss)
            pred_loss = bs_model.prediction_loss(pred, next_states)
            loss += pred_loss


        loss.backward()

        dynamics_loss.append(loss.item())

        torch.nn.utils.clip_grad_norm_(dynamics.parameters(), 0.5)

        optimizer.step()

    return loss.item(), dynamics_loss




def train_policy(optimizer, policy: PixPolicy, dynamics: EnsembleDynamicsPix,
                 replay: PixExperienceReplay,
                 replay_warmup: PixExperienceReplay, pol_iters=5):
    """
    Train_policy trains the policy model, i.e., optimizes the policy parameters.
    First, it samples initial states from the replay buffers and forms the state variable
    by adding past telemetry. Next, the policy outputs (decides) the actions, and the
    dynamics predicts the next state, the mean over the model in the ensemble.
    Then, it iterates the process over the planning horizon, collects the loss (-reward)
    at each time step, and backpropagate the cumulative loss to policy parameters.

    :param policy:        policy model to be optimized
    :param dynamics:      the dynamics model used for predicting the next states
    :param optimizer:     optimizer for the gradient decent
    :param replay:        new data
    :param replay_warmup: warm-up data
    :prama pol_iter:      number of gradient steps in training
    :return loss:         loss on the last forward pass
    """

    dynamics.train()
    policy.train()


    for p in dynamics.parameters():
        p.requires_grad_(False)


    policy_loss = []
    for i in range(pol_iters):
        optimizer.zero_grad()

        if torch.rand(1) > train_warmup_percent:
            sample = replay.sample_contiguous(n_history, episode_length, batch_size).to(device1)
        else:
            sample = replay_warmup.sample_contiguous(n_history, episode_length, batch_size).to(device1)

        obs_hist, act_hist, cmd_hist, _ = unfold(sample)
        b = obs_hist.shape[0]

        # the policy acts after the last image: it sees the n_history images and the n_history - 1 earlier actions
        past_act = act_hist[:, :-1]                         #shape (batch_size, n_history - 1, 11, 11)
        past_cmd = cmd_hist[:, :-1]

        losses = torch.zeros(b, device=device1)

        #reward over the horizon timeframe
        for t in range(0, planning_horizon):
            action = policy(obs_hist, past_act, past_cmd)   # shape (batch_size, 1, 11, 11)

            # the environment integrates the action: c_t = leak * c_{t-1} + a_t
            new_cmd = leak * past_cmd[:, -1:] + action
            act_full = torch.cat([past_act, action], dim=1)
            cmd_full = torch.cat([past_cmd, new_cmd], dim=1)

            next_state = dynamics(obs_hist, act_full, cmd_full)   # shape (batch_size, 5, 4, H, W)
            next_state = torch.mean(next_state, dim=1)            # mean over the ensemble

            #sum up of rewards over the horizon time frame
            losses += loss_fn(next_state, action)

            # roll history (0 index is removed)
            obs_hist = torch.cat([obs_hist[:, 1:], next_state.unsqueeze(1)], dim=1)
            past_act = act_full[:, 1:]
            past_cmd = cmd_full[:, 1:]

        loss = losses.mean()
        loss.backward()
        policy_loss.append(loss.item())
        optimizer.step()

    for p in dynamics.parameters():
        p.requires_grad_(True)

    return loss.item(), policy_loss




@torch.no_grad()
def run_episode_policy(past_obs, past_act, past_cmd, obs, cmd, replay, policy, sigma, episode_length, environment,
                       current_iteration, atm_OPD, telemetry, episode):
    """
    runs an episode on policy; every frame goes to `telemetry`

    :param past_obs:  (1, n_history - 1, 4, H, W) previous images      :param obs: current image (4, H, W)
    :param past_act:  (1, n_history - 1, 11, 11) previous actions       :param cmd: current integrated command
    :param past_cmd:  (1, n_history - 1, 11, 11) previous commands
    :return reward_sum, past_obs, past_act, past_cmd, obs, cmd
    """

    policy.eval()
    reward_sum = 0

    conditional = False
    for t in range(episode_length):

        obs_hist = torch.cat([past_obs, obs.unsqueeze(0).unsqueeze(0)], dim=1)
        if integrator == True:
            action = gain * pixels.reconstruct(obs).unsqueeze(0).unsqueeze(0)
            conditional = False
        else:
            action = policy(obs_hist, past_act, past_cmd)                   #shape (1, 1, 11, 11)
            conditional = True


        state, INFO = environment.step(action.squeeze(), atm_OPD)
        next_obs = pixels()
        telemetry.record(INFO, episode, 'policy')

        if t % 100 == 0:
            print(f"Strehl ratio episode policy: {INFO['strehl']}")
            print(f'current residual iteration: {environment.CURRENT_STEPS}')
            if conditional:
                print('policy_network')

        new_cmd = leak * cmd + action.squeeze()

        # roll telemetry data with new data
        past_obs = obs_hist[:, 1:]
        past_act = torch.cat([past_act[:, 1:], action], dim=1)
        past_cmd = torch.cat([past_cmd[:, 1:], new_cmd.unsqueeze(0).unsqueeze(0)], dim=1)

        reward_sum += torch.sum(state.flatten() ** 2)

        replay.append(obs, action.squeeze(), new_cmd)

        obs, cmd = next_obs, new_cmd

    return reward_sum, past_obs, past_act, past_cmd, obs, cmd




def run_episode_warmup(replay, replay_warmup, sigma, episode_length, filter, xvalid, yvalid, environment, atm_OPD, telemetry, episode):
    """
    runs an episode on integrator with added noise in control signals. Starts always with a flat mirror
    dynamics model is not trained; every frame goes to `telemetry`.
    The integrator acts on the reconstructed residual (state); the replay buffers store the images.

    :return reward_sum, past_obs, past_act, past_cmd, obs, cmd
    """

    reward_sum = 0
    state = environment.flatten_dm().to(device0)
    obs = pixels()
    cmd = torch.zeros((data_shape, data_shape), device=device0)
    past_obs = torch.zeros(1, (n_history - 1), *obs.shape, device=device0)  # keep telemetry in memory for the next episode
    past_act = torch.zeros(1, (n_history - 1), data_shape, data_shape, device=device0)
    past_cmd = torch.zeros(1, (n_history - 1), data_shape, data_shape, device=device0)


    for t in range(episode_length):
        action = gain * state.unsqueeze(0).unsqueeze(0)
        noisy  = sample_noise(sigma, filter, xvalid, yvalid)
        action = action + noisy.unsqueeze(0).unsqueeze(0) #manual injection of noise


        next_state, INFO = environment.step(action.squeeze(), atm_OPD)
        next_state = next_state.to(device0)
        next_obs = pixels()
        telemetry.record(INFO, episode, 'warmup')

        if t % 100 == 0:
            print(f"Strehl ratio episode warmup: {INFO['strehl']}")
            print(f'current residual iteration: {environment.CURRENT_STEPS}')

        new_cmd = leak * cmd + action.squeeze()

        past_obs = torch.cat([past_obs[:, 1:], obs.unsqueeze(0).unsqueeze(0)], dim=1)  # roll telemetry
        past_act = torch.cat([past_act[:, 1:], action], dim=1)
        past_cmd = torch.cat([past_cmd[:, 1:], new_cmd.unsqueeze(0).unsqueeze(0)], dim=1)

        reward_sum += torch.sum(state.flatten() ** 2)

        action_to_save = action.squeeze()
        replay.append(obs, action_to_save, new_cmd)

        #added to replay warmup (this condition is always true btw)
        if sigma >= min_sigma:
            replay_warmup.append(obs, action_to_save, new_cmd)

        state, obs, cmd = next_state, next_obs, new_cmd

    return reward_sum, past_obs, past_act, past_cmd, obs, cmd


def loss_fn(state, action):
    """the loss function, i.e, negative reward, for policy training. `state` is a predicted image (B, 4, H, W): it is
    reconstructed to the DM grid first, so the loss is the DM-space loss of the original."""

    residual = pixels.reconstruct(state)                    # (B, 11, 11)
    return residual.pow(2).mean() + loss_penalty*action.pow(2).mean()


def name_tag(env):
    return f"r0_{env.atm.r0:.3f}_V0_{env.atm.V0:.3f}_L0_{env.atm.L0:.3f}_tboil_{env.atm.t_boiling[0]:.3f}"


def main():
    global sample_shape, leak, pixels
    env = pwfs_env_test(device=device)
    sample_shape = env.dm.nValidAct
    leak = env.LEAK
    pixels = PyramidPixels(env)
    assert env.grid_shape == (data_shape, data_shape), (env.grid_shape, data_shape)
    print(f'pixel input {pixels.shape} ({pixels.n_valid} valid pixels), leak {leak}, frame delay {env.frame_delay}')

    savedir = config['saving']['savedir']
    if savedir is None:
        savedir = os.path.join(PWFS, 'runs', datetime.date.today().isoformat(), config['saving']['run_name'])
    loaddir = os.path.join(PWFS, 'runs', 'saved_pix')   # copy the models and replay buffers you want use here!!

    os.makedirs(savedir, exist_ok=True)


    a = time.perf_counter()
    n_frames = (warmup_episodes + iters) * episode_length
    atm_path = config['environment']['atm_path']
    atm_OPD = None
    if atm_path is not None:
        atm_OPD = np.load(atm_path, mmap_mode='r')
        if atm_OPD.shape[0] < n_frames:
            raise ValueError(f'{atm_path} holds {atm_OPD.shape[0]} frames, the run needs {n_frames}')
        print(f'replaying the OPD sequence {atm_path}')
    else:
        print('evolving atmosphere (no OPD sequence given)')

    tag = f"{config['saving']['run_name']}_{name_tag(env)}"
    telemetry = Telemetry(savedir, tag, n_frames, env, config['saving']['save_residual_opd'])

    #RL start

    with open(os.path.join(savedir, f"config.txt"), 'w') as convert_file:
        convert_file.write(json.dumps(config))
    with open(os.path.join(savedir, f"env_param.txt"), 'w') as convert_file:
        convert_file.write(json.dumps({k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in env.param.items()}))

    # controlled KL modes on the valid actuators (exploration noise and the policy's projection)
    M2C = env.M2C_CL
    KL_projection = M2C @ np.linalg.pinv(M2C)
    KL_projection = torch.from_numpy(np.asarray(KL_projection)).float()

    mask = env.mask.to(device1)
    dm_x, dm_y = torch.where(mask)

    #dm_x and dm_y are INDICES where the actuators are valid
    xvalid0 = dm_x.to(torch.int32).to(device0).squeeze()
    yvalid0 = dm_y.to(torch.int32).to(device0).squeeze()


    f16 = config['replay_buffers']['pixels_float16']
    replay = PixExperienceReplay(pixels.shape, (data_shape, data_shape), replay_size * episode_length, float16=f16)
    replay_warmup = PixExperienceReplay(pixels.shape, (data_shape, data_shape), warmup_memory * episode_length, float16=f16)


    #-----------------------------------MODEL_initialisation-----------------------------------#
    p, nf = config['pix'], config['NN_models']['filters_per_layer']
    reg_scale = pixels.shape[-1] * env.tel.D / env.wfs.nSubap / (data_shape * env.dm.pitch)   # image extent / DM grid extent
    dynamics = EnsembleDynamicsPix(lambda: PixDynamics(pixels.mask, n_history, nf, reg_scale, p['learn_registration'],
                                                       p['skip_frames'], p['dm_response'], pixels.int_mat, mask,
                                                       env.frame_delay, p['max_lag'], pixels.recon, p['recon_weight']),
                                   config['NN_models']['n_ensemble']).to(device1)
    def make_policy():
        return PixPolicy(n_history, pixels.mask, mask, KL_projection, nf, config['NN_models']['action_clamp'], reg_scale,
                         p['learn_registration'], pixels.recon if p['integrator_skip'] else None, gain).to(device1)
    policy = make_policy()
    policy_copy = make_policy().eval()
    policy_copy.load_state_dict(policy.state_dict())

    dynamics_optimizer = optim.AdamW(dynamics.parameters(), weight_decay = 1e-3)
    policy_optimizer = optim.AdamW(policy.parameters(), weight_decay = 1e-3)

    dynamics_optimizer1 = optim.AdamW(dynamics.parameters(), weight_decay = 1e-3)
    policy_optimizer1 = optim.AdamW(policy.parameters(), weight_decay = 1e-3)

    sigma = initial_sigma
    rewards = torch.zeros(iters + warmup_episodes)

    obs, _= env.reset(atm_OPD, seed = env.seed)


    if not config['save_and_load']['load_warmup_buffer']:
        for i in range(warmup_episodes): #warmup_episodes
            start = time.time()
            #-----------------------------------sample generation-----------------------------------#
            reward_sum, past_obs, past_act, past_cmd, obs, cmd = run_episode_warmup(replay, replay_warmup, sigma, episode_length, KL_projection.to(device0), xvalid0, yvalid0, env, atm_OPD, telemetry, i)

            rewards[i] = reward_sum
            telemetry.save()

            sigma -= (initial_sigma / (warmup_episodes / 1))
            sigma = max(0, sigma)
            end = time.time()

            print(
                f'******************************************** \n Warm up {i} complete ({end - start:.2f}s) \n\t reward:{reward_sum:.3f} \n\t {telemetry.summary(last=episode_length)} \n********************************************')


    #saving and loading data
    if config['save_and_load']['save_warmup_buffer']:
        for name, buf in [('warmup', replay_warmup), ('replay', replay)]:
            torch.save({'states': buf.states, 'actions': buf.actions, 'cmds': buf.cmds, 'len': buf.len},
                       os.path.join(savedir, f"{name}_buffer.pt"))
        print(f'--------------------------------------------\n warmup buffer saved! \n--------------------------------------------')

    if config['save_and_load']['load_warmup_buffer']:
        for name, buf in [('warmup', replay_warmup), ('replay', replay)]:
            d = torch.load(os.path.join(loaddir, f"{name}_buffer.pt"))
            buf.states, buf.actions, buf.cmds = d['states'], d['actions'], d['cmds']
            buf.set_len(d['len'])
        obs = pixels()
        cmd = torch.zeros((data_shape, data_shape), device=device0)
        past_obs = torch.zeros(1, (n_history - 1), *obs.shape, device=device0)
        past_act = torch.zeros(1, (n_history - 1), data_shape, data_shape, device=device0)
        past_cmd = torch.zeros(1, (n_history - 1), data_shape, data_shape, device=device0)
        print(f'--------------------------------------------\n warmup buffer loaded! \n--------------------------------------------')

    if config['save_and_load']['load_models_pretrained']:
        dynamics.load_state_dict(
            torch.load(os.path.join(loaddir, f"dynamics_pretrained.pt"), map_location=lambda storage, loc: storage))
        policy.load_state_dict(
            torch.load(os.path.join(loaddir, f"policy_pretrained.pt"), map_location=lambda storage, loc: storage))
        policy_copy.load_state_dict(policy.state_dict())

        print(
            f'--------------------------------------------\n Pretrained models loaded! \n--------------------------------------------')


    elif replay_warmup.len > episode_length:
        start_time = time.time()

        # -----------------------------------dynamics train-----------------------------------#
        print("start_training")
        dyn_loss, dynamics_loss = train_dynamics(dynamics, dynamics_optimizer1, replay_warmup, replay_warmup,
                                  dyn_iters=config['training']['dynamics_grad_steps_warmup'])

        # -----------------------------------policy train-----------------------------------#
        pol_loss, policy_loss = train_policy(policy_optimizer1, policy, dynamics, replay_warmup, replay_warmup,
                                pol_iters=config['training']['policy_grad_steps_warmup'])


        policy_copy.load_state_dict(policy.state_dict())

        print(
            f'--------------------------------------------\n Warmup training ({time.time() - start_time:.2f}s). \n\t dyn:{1000 * dyn_loss:.4f} pol:{1000 * pol_loss:.4f} \n\t {dynamics.models[0].describe()} \n--------------------------------------------')

        np.save(f"{savedir}/dynamics_loss.npy", dynamics_loss)
        np.save(f"{savedir}/policy_loss.npy", policy_loss)

        plt.figure()
        plt.subplot(121)
        plt.title("dynamics_loss warmup")
        plt.plot(dynamics_loss)
        plt.grid(True)
        plt.yscale('log')
        plt.subplot(122)
        plt.title("policy_loss warmup")
        plt.grid(True)
        plt.plot(policy_loss)
        plt.yscale('log')
        plt.savefig(os.path.join(savedir, 'warmup_training_loss.png'))
        plt.close()


    if config['save_and_load']['save_models_pretrained']:
        torch.save(dynamics.state_dict(), os.path.join(savedir, f"dynamics_pretrained.pt"))
        torch.save(policy.state_dict(), os.path.join(savedir, f"policy_pretrained.pt"))

        print(f'--------------------------------------------\n Pretrained models saved! \n--------------------------------------------')

    for p_ in policy_copy.parameters():
        p_.grad = None



    env.flatten_dm()
    obs = pixels()
    cmd = torch.zeros((data_shape, data_shape), device=device0)
    for i in range(iters):

        start = time.time()
        current_iteration = i

        reward_sum, past_obs, past_act, past_cmd, obs, cmd = run_episode_policy(past_obs, past_act, past_cmd, obs, cmd, replay,
                                                                                policy_copy, sigma, episode_length, env,
                                                                                current_iteration, atm_OPD, telemetry,
                                                                                warmup_episodes + i)

        rewards[i + warmup_episodes] = reward_sum
        telemetry.save()


        start_time = time.time()
        #sequential training (as the original)
        print('training dynamics not in training thread')
        dyn_loss, dynamics_loss = train_dynamics(dynamics, dynamics_optimizer, replay, replay_warmup,
                                                 dyn_iters=config['training']['dynamics_grad_steps'])

        print('training policy not in training thread')
        pol_loss, policy_loss = train_policy(policy_optimizer, policy, dynamics, replay, replay_warmup,
                                             pol_iters=config['training']['policy_grad_steps'])

        policy_copy.load_state_dict(policy.state_dict())

        print(f'--------------------------------------------\n training ({time.time() - start_time:.2f}s). \n\t dyn:{1000*dyn_loss:.4f} pol:{1000*pol_loss:.4f} \n--------------------------------------------')

        print(
            f'******************************************** \n Iteration {i} complete ({time.time() - start:.2f}s) \n\t reward:{reward_sum:.3f} \n\t {telemetry.summary(last=episode_length)} \n********************************************')

    # ---------------------------------------------------results---------------------------------------------------#
    path = telemetry.save(rewards=rewards.numpy(), episode_length=episode_length, warmup_episodes=warmup_episodes,
                          iterations=iters, atm_path='' if atm_path is None else atm_path)
    print(f'telemetry: {path}')
    print(f"warm-up: {telemetry.summary('warmup')}")
    print(f"policy:  {telemetry.summary('policy')}, last episode {telemetry.summary('policy', last=episode_length)}")
    print(f'dynamics model 0: {dynamics.models[0].describe()}')

    torch.save(rewards, os.path.join(savedir, f"rewards.pt")) #reward sum for each episode
    torch.save(dynamics.state_dict(), os.path.join(savedir, f"dynamics_final.pt"))
    torch.save(policy.state_dict(), os.path.join(savedir, f"policy_final.pt"))

    print("data saved!")

    b = time.perf_counter()
    print(b-a)



if __name__ ==  '__main__':
    main()
