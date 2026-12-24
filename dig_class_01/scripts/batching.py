"""
Contains the following functions
1. shuffle_dataset
2. gen_batches
3. get_num_batches
"""

from pathlib import Path
import numpy as np
import pandas as pd

from visual import load_print, function_header

train, val, split = pd.read_pickle("../data/mnist.pkl")


# function that shuffles the dataset before training
def shuffle_dataset(split):
    x_split, y_split = split
    split_len = len(x_split)
    np.random.seed(42)
    #  Fisher Yates (Knuth) Shuffle algorithm
    idx = np.random.permutation(split_len)

    x_shuffle = x_split[idx]
    y_shuffle = y_split[idx]

    return (x_shuffle, y_shuffle)


# function that generates batches amongst train and val splits
def gen_batches(split, batch_size):
    x_split, y_split = split
    x_batch = []
    y_batch = []
    x_temp = []
    y_temp = []

    for img, label in zip(x_split, y_split):
        x_temp.append(img)
        y_temp.append(label)

        if len(x_temp) == batch_size:
            x_batch.append(x_temp)
            y_batch.append(y_temp)
            x_temp = []
            y_temp = []

    if x_temp:
        x_batch.append(x_temp)
        y_batch.append(y_temp)

    return x_batch, y_batch


# to get number of generated batches
def get_num_batches(split, split_name, batch_size):
    x_batch, y_batch = gen_batches(split, batch_size)
    print(f"Num x_{split_name} batch: {len(x_batch)}")
    print(f"Num y_{split_name} batch: {len(y_batch)}")


# Test cases
def gen_batches_test():
    load_print("Executing test cases for the gen_batches function...")
    gen_batches(train, 64)


def get_num_batches_test():
    load_print("Executing test cases for the get_num_batches function...")
    get_num_batches(train, "train", 64)
    get_num_batches(val, "val", 64)


if __name__ == "__main__":
    function_header("Executing test cases for the batching.py file")
    # gen_batches_test()
    get_num_batches_test()
