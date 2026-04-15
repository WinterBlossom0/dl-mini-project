import numpy as np
import torch
from torch.utils.data import Dataset
from scipy import interpolate


class ECGAugmentations:
    def __init__(self, p=0.5, p_time_warp=0.3):
        self.p = p
        self.p_time_warp = p_time_warp

    def time_warping(self, x, sigma=0.1, num_knots=3):
        orig_steps = np.arange(x.shape[-1])
        random_warps = np.random.normal(loc=1.0, scale=sigma, size=(num_knots + 2))
        warp_steps = np.linspace(0, x.shape[-1] - 1, num=num_knots + 2)
        cs = interpolate.CubicSpline(warp_steps, random_warps)
        warped_steps = cs(orig_steps) * orig_steps
        warped_steps = np.clip(warp_steps, 0, x.shape[-1] - 1)
        cs_signal = interpolate.CubicSpline(orig_steps, x)
        return cs_signal(warped_steps)

    def gaussian_noise(self, x, snr_db=25):
        signal_power = np.mean(x ** 2)
        noise_power = signal_power / (10 ** (snr_db / 10))
        noise = np.random.normal(0, np.sqrt(noise_power), size=x.shape)
        return x + noise

    def amplitude_scaling(self, x, scale_range=(0.9, 1.1)):
        scale = np.random.uniform(scale_range[0], scale_range[1])
        return x * scale

    def time_shift(self, x, max_shift=10):
        shift = np.random.randint(-max_shift, max_shift)
        return np.roll(x, shift)

    def __call__(self, x):
        x_aug = x.copy()
        if np.random.random() < self.p_time_warp:
            x_aug = self.time_warping(x_aug)
        if np.random.random() < self.p:
            x_aug = self.gaussian_noise(x_aug)
        if np.random.random() < self.p:
            x_aug = self.amplitude_scaling(x_aug)
        if np.random.random() < self.p:
            x_aug = self.time_shift(x_aug)
        return x_aug


class SimCLRDataset(Dataset):
    def __init__(self, signals, augmentations=None):
        self.signals = signals
        self.augmentations = augmentations if augmentations else ECGAugmentations(p=0.3, p_time_warp=0.1)

    def __len__(self):
        return len(self.signals)

    def __getitem__(self, idx):
        x = self.signals[idx]
        x1 = self.augmentations(x)
        x2 = self.augmentations(x)
        x1 = torch.FloatTensor(x1).unsqueeze(0)
        x2 = torch.FloatTensor(x2).unsqueeze(0)
        return x1, x2


class SupervisedDataset(Dataset):
    def __init__(self, signals, labels, augmentations=None):
        self.signals = signals
        self.labels = labels
        self.augmentations = augmentations

    def __len__(self):
        return len(self.signals)

    def __getitem__(self, idx):
        x = self.signals[idx]
        y = self.labels[idx]
        if self.augmentations:
            x = self.augmentations(x)
        x = torch.FloatTensor(x).unsqueeze(0)
        y = torch.LongTensor([y])[0]
        return x, y
