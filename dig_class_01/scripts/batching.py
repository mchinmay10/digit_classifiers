from pathlib import Path
import numpy as np
import pandas as pd


# function that shuffles the dataset before training
def shuffle_dataset(split):
    x_split, y_split = split
    split_len = len(x_split)
    np.random.seed(42)
    idx = np.random.permutation(split_len)

    x_shuffle = x_split[idx]
    y_shuffle = y_split[idx]

    return (x_shuffle, y_shuffle)
