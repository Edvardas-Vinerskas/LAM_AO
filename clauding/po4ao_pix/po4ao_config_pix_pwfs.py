"""Configuration of the pixel-space PO4AO on pwfs_env_test (po4ao_pix_pwfs.py).

Same layout and, where they apply, the same values as clauding/pwfs_env_test/po4ao_config_pwfs_env_test.py (the
original po4ao_config_PAPYRUS.py). Changes, all because one observation is now 4 x 78 x 78 pyramid pixels instead
of 11 x 11 commands:
    MDP.n_history          64 -> 8    (8 frames x 4 pupil images per network input)
    RL.warmup_episodes     50 -> 10   and replay_buffers 20 / 50 -> 10 / 10: one buffer of 10 episodes of 800
                                      frames is 0.4 GB in float16
    NN_models.training_batch 128 -> 32, filters_per_layer 16 -> 32 (as clauding/po4ao_pix)
    NN_models.linear       not used   (the pixel networks are not linear)
    new section 'pix'      the pixel-space models (po4ao_models_pix.py)
"""

config = {
    'RL': {
        'iterations':  50,
        'episode_length': 800,
        'warmup_episodes':  20,
        'max_sigma':  0.01, # in DM command units (as po4ao_config_pwfs_env_test.py)
        'min_sigma':0,
        'loss_function_penalty':0.1
    },
    'training': {
        'dynamics_grad_steps':  10,
        'policy_grad_steps':  10,
        'dynamics_grad_steps_warmup':  300,
        'policy_grad_steps_warmup':  300,
    },
    'MDP': {
        'n_history':32,
        'planning_horizon': 4,
        'data_shape': 11, # set by the DM
    },
    'replay_buffers': {
        'replay_size': 20,
        'warmup_memory': 20,
        'train_warmup_percent': 0.2,
        'pixels_float16': True,      # store the pixel images in float16 (they are of order 1, see pyramid_pixels.py)
    },
    'integrator':{
        'gain': 0.3, # only for the warm up, and the starting gain of the policy's integrator path
        'n_modes': 80,
        'integrator':False # use the integrator as policy
    },
    'NN_models':{
        'filters_per_layer':32,
        'training_batch':64,
        'n_ensemble':5,
        'action_clamp':1.0,
    },
    'pix': {
        'dm_response': 'interaction_matrix',   # 'interaction_matrix': the DM part of the image comes from the calibrated
                                               # interaction matrix (learned optical gain and delay); 'learned': the
                                               # network learns the response to the actions by itself
        'max_lag': 3,               # the DM may be seen 1..max_lag frames after its command (the delay is learned)
        'recon_weight': 10.0,       # dynamics loss = pixel MSE + recon_weight * MSE after reconstruction
        'integrator_skip': True,    # policy = gain * reconstructed newest image + network (starting at zero)
        'learn_registration': True,
        'skip_frames': 2,
    },
    'save_and_load':{
        'save_models_pretrained': True,
        'load_models_pretrained':False,
        'save_warmup_buffer': False, # the pixel buffers are large
        'load_warmup_buffer': False,
    },
    'environment': {
        'atm_path': "C:/Users/evinerskas/PycharmProjects/LAM_AO/clauding/pwfs_env_test/generated_atm/atm_OPDs_r0_0.070_V0_3.999_L0_30.000_tboil_0.000.npy",           # None: evolving atmosphere; or an OPD sequence from pwfs_main.atm_gen
        'torch_device': 'auto',
    },
    'saving': {
        'savedir': "clauding/pwfs_env_test/runs/11_24/run_1",            # None: clauding/pwfs_env_test/runs/<date>/<run_name>
        'run_name': 'po4ao_pix',
        'save_residual_opd': True,
    },
}
