"""PyTorch dataset backed by merged rollout data."""

import os
import threading

import h5py
import torch
from torch.utils.data import Dataset
from torchvision import transforms


class CarRacingDataset(Dataset):
    """Read frames lazily, with one HDF5 handle per process.

    A lock serializes reads if a dataset instance is used by multiple threads.
    After a fork/spawn or pickle round-trip, the child opens its own file.
    """

    def __init__(self, h5_path="car_racing_data_128.h5", transform=None):
        self.h5_path = str(h5_path)
        self.transform = transform or transforms.ToTensor()
        with h5py.File(self.h5_path, "r") as h5_file:
            shape = h5_file["images"].shape
            if len(shape) != 4 or shape[2:] != (96, 96):
                raise ValueError(f"Expected grayscale rollout frames, got image shape {shape}")
            self.num_episodes, self.max_steps = shape[:2]
        self.total_frames = self.num_episodes * self.max_steps
        self._h5_file = None
        self._owner_pid = None
        self._lock = threading.RLock()

    def __len__(self):
        return self.total_frames

    def _file(self):
        pid = os.getpid()
        if self._h5_file is None or self._owner_pid != pid:
            self.close()
            self._h5_file = h5py.File(self.h5_path, "r")
            self._owner_pid = pid
        return self._h5_file

    def __getitem__(self, index):
        if not 0 <= index < self.total_frames:
            raise IndexError(index)
        episode, step = divmod(index, self.max_steps)
        with self._lock:
            h5_file = self._file()
            image = h5_file["images"][episode, step]
            action = h5_file["actions"][episode, step]
            reward = h5_file["rewards"][episode, step]
            done = h5_file["dones"][episode, step]
        return (
            self.transform(image),
            torch.as_tensor(action, dtype=torch.float32),
            torch.as_tensor(reward, dtype=torch.float32),
            torch.as_tensor(done, dtype=torch.bool),
        )

    def close(self):
        if getattr(self, "_h5_file", None) is not None:
            self._h5_file.close()
            self._h5_file = None
            self._owner_pid = None

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_h5_file"] = None
        state["_owner_pid"] = None
        state["_lock"] = None
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._lock = threading.RLock()

    def __del__(self):
        self.close()
