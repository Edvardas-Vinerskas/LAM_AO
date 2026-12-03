"""PO4AO configuration for pwfs_env_test.

The 'RL', 'training', 'replay_buffers', 'integrator' and 'NN_models' values are those of
PAPYRIIS_2stage_CNN_RL/po4ao_config_PAPYRUS.py. Changes: 'MDP' has a single 'data_shape' (one DM, 11 x 11), and two
sections are new: 'environment' (where the turbulence comes from, torch device) and 'saving'.
"""

config = {
    'RL': {
        'iterations':  50,
        'episode_length': 800,
        'warmup_episodes':  20,
        'max_sigma':  0.01, 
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
    },
    'integrator':{
        'gain': 0.3, # only for the warm up (0.3 on sky)
        'leak': 0.99, # also for RL (the environment applies param['leak'] of parameterFile_pwfs_env_test.py)
        'n_modes': 80,
        'integrator':False # use the integrator as policy
    },
    'NN_models':{
        'filters_per_layer':32,
        'training_batch':64,
        'initial_std':0.01,
        'initial_mean':0,
        'linear':False, # True: linear dynamics and policy (no activations, biases or policy clamp)
    },
    'save_and_load':{
        'save_models_pretrained': True,
        'load_models_pretrained':False,
        'save_warmup_buffer': True,
        'load_warmup_buffer': False,
    },
    'environment': {
        # None: the atmosphere evolves inside the environment (atm.update() at every step).
        # A path: an OPD sequence written by pwfs_main.atm_gen (atm_OPDs_<tag>.npy, read memory-mapped); it must hold
        # at least (warmup_episodes + iterations) * episode_length frames.
        'atm_path': "C:/Users/evinerskas/PycharmProjects/LAM_AO/clauding/pwfs_env_test/generated_atm/atm_OPDs_r0_0.070_V0_3.999_L0_30.000_tboil_0.000.npy",
        'torch_device': 'auto', # 'auto': cuda if available, else cpu (networks and observations)
    },
    'saving': {
        'savedir': "clauding/pwfs_env_test/runs/11_24/run_1_og",             # None: clauding/pwfs_env_test/runs/<date>/<run_name>
        'run_name': 'po4ao',
        'save_residual_opd': True,   # residual OPD of every frame on the pupil pixels, float32 (18 kB per frame)
    },
}
