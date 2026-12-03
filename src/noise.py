import numpy as np


def add_noise(x, sigma, seed=42):
    clean = np.asarray(x,dtype=np.float32) / 255.0 ## normalize within [0,1]
    white_noise = np.random.RandomState(seed).normal(0, sigma, clean.shape) 
    x = clean + white_noise
    x = np.clip(x,0.0,1.0) ## prevent x out of [0,1] due to addition of white noise
    return x.astype(np.float32)