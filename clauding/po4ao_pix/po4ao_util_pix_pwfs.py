"""Replay buffer of the pixel-space PO4AO: EfficientExperienceReplay of po4ao_util_PAPYRUS.py with three changes.

  * it also stores the integrated command c_t = leak * c_{t-1} + a_t: the pixel dynamics needs it to compute what
    the WFS sees of the DM (through the interaction matrix), and it cannot be rebuilt from the actions inside a
    sampled window (the command at the start of the window is unknown)
  * the pixel images can be stored in float16 (they are of order 1)
  * no next_states: the training functions of the original take the next state as the last frame of a sampled
    window (states[:, -1]), so next_states was never read
"""

import torch


class PixExperienceReplay():

    def __init__(self, state_shape, action_shape, max_size=100000, warmup_memory=0, float16=True):
        self.max_size = max_size
        dtype = torch.float16 if float16 else torch.float32
        self.states = torch.empty(max_size, *state_shape, dtype=dtype)
        self.actions = torch.empty(max_size, *action_shape)
        self.cmds = torch.empty(max_size, *action_shape)

        self.len = 0
        self.index_write = 0
        self.warmup_memory = warmup_memory

    # appends a single state, action and integrated command
    def append(self, obs, action, cmd):
        self.states[self.index_write] = obs
        self.actions[self.index_write] = action
        self.cmds[self.index_write] = cmd

        self.index_write += 1

        if self.len < self.max_size:
            self.len += 1

        if self.index_write == self.max_size:
            print('Experience Replay Full')
            self.index_write = self.warmup_memory

    # randomly samples windows of horizon + 1 consecutive frames inside an episode, as the original
    def sample_contiguous(self, horizon, max_ts, batch_size=32):
        inds = torch.randint(0, max_ts - (horizon + 1), size=(batch_size, ))
        inds += torch.randint(0, len(self) // max_ts, size=(batch_size, )) * max_ts

        indices = torch.cat([torch.arange(ind, ind + horizon + 1) for ind in inds])

        return PixReplaySample(self.states[indices], self.actions[indices], self.cmds[indices])

    def __len__(self):
        return self.len

    def set_len(self, index):
        self.len = index
        self.index_write = index


class PixReplaySample():
    def __init__(self, states, actions, cmds):
        self.states = states
        self.actions = actions
        self.cmds = cmds

    def state(self):
        return self.states

    def action(self):
        return self.actions

    def cmd(self):
        return self.cmds

    def __len__(self):
        return len(self.states)

    def to(self, device):
        self.states = self.states.to(device).float()
        self.actions = self.actions.to(device)
        self.cmds = self.cmds.to(device)
        return self
