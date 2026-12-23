import pandas as pd
import inspect
import executing
import pickle
from pathlib import Path

from data_helper import (
    normalize_dataset,
    one_hot_encode_dataset,
    is_valid_flattening_dataset,
    is_valid_norm_dataset,
    is_valid_label_dataset,
    is_valid_encoding_dataset,
)
from visual import function_header, border_print_v1


def preprocess_dataset(dataset: Path):
    function_header("Executing preprocessing of dataset")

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
    train = (norm_x_train, one_hot_y_train)
    val = (norm_x_val, one_hot_y_val)
    test = (norm_x_test, y_test)

    preprocessed_dataset = (train, val, test)

    with open("../data/preprocessed_mnist.pkl", "wb") as f:
        pickle.dump(preprocessed_dataset, f)


def validate_preprocessed_split(split):
    frame = inspect.currentframe().f_back
    source_node = executing.Source.executing(frame).node
    argument_name = source_node.args[0].id

    x_split, y_split = split

    border_print_v1(f"{argument_name} validation")

    if is_valid_flattening_dataset(x_split):
        print(f"Flattening validation done for {argument_name}")
    else:
        print(f"Flattening validation failed for {argument_name}")

    if is_valid_norm_dataset(x_split):
        print(f"Normalization validation done for {argument_name}")
    else:
        print(f"Normalization validation failed for {argument_name}")

    if argument_name == "test":
        if is_valid_label_dataset(y_split):
            print(f"Label validation done for {argument_name}")
        else:
            print(f"Label validation failed for {argument_name}")
    else:
        if is_valid_encoding_dataset(y_split):
            print(f"One hot encoding validation done for {argument_name}")
        else:
            print(f"One hot encoding validation failed for {argument_name}")

    # if is_valid_encoding_dataset(y_split)


def validate_preprocessed_dataset(dataset: Path):
    function_header("Executing validation of preprocessed dataset")

    train, val, test = pd.read_pickle(dataset)

    # Validating train, val, test datasets
    validate_preprocessed_split(train)
    validate_preprocessed_split(val)
    validate_preprocessed_split(test)


if __name__ == "__main__":
    dataset = Path("../data") / "mnist.pkl"
    preprocessed_dataset = Path("../data") / "preprocessed_mnist.pkl"
    if preprocessed_dataset.is_file():
        print("Preprocessing already done")
    else:
        preprocess_dataset(dataset)
    validate_preprocessed_dataset(preprocessed_dataset)
