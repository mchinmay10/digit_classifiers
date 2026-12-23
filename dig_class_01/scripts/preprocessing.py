import pandas as pd

from data_helper import normalize_dataset, one_hot_encode_dataset


def preprocess_dataset(dataset: str):
    train, val, test = pd.read_pickle(dataset)

    # Split train, val, test
    x_train, y_train = train
    x_val, y_val = val
    x_test, y_test = test

    # Normalize images in train, val, test
    norm_x_train = normalize_dataset(x_train)
    norm_x_val = normalize_dataset(x_val)
    norm_x_test = normalize_dataset(x_test)

    # One hot encode the labels in train, val
    one_hot_y_train = one_hot_encode_dataset(y_train)
    one_hot_y_val = one_hot_encode_dataset(y_val)

    # Pack all the ready datasets
    train = norm_x_train, one_hot_y_train
    val = norm_x_val, one_hot_y_val
    test = norm_x_test, y_test


def validate_preprocessed_dataset(dataset: str): ...
