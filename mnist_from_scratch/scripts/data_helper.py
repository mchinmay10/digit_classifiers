"""
Contains the following functions (implemented from scratch)
1. flatten
2. vector_length
3. count_nonzero
4. normalize
5. is_valid_label
"""

import time

from test_img import TEST_IMAGE
from visual import function_header


# flatten function from scratch
def flatten(image: list[list]):
    flattened_img = []

    rows = len(image)

    for i in range(rows):
        flattened_img += image[i]

    return flattened_img


# function to validate the flattening function
def is_valid_flattening(flat_img):
    return True if len(flat_img) == 784 else False


def is_valid_flattening_dataset(flat_imgs):
    for img in flat_imgs:
        if is_valid_flattening(img):
            pass
        else:
            return False
    return True


# length of a vector from scratch
def vector_length(x):
    len = 0

    for _ in x:
        len += 1
    return len


# calculate nonzero elements in a vector
def count_nonzero(x):
    nonzero = 0

    for element in x:
        if element != 0:
            nonzero += 1

    return nonzero


# normalize the flattened image vector
def normalize(x):
    normalized_img = []

    for element in x:
        format_element = round(element / 255, 3)
        normalized_img.append(format_element)

    return normalized_img


# normalize a complete dataset of image vectors
def normalize_dataset(images):
    norm_images = []
    for image in images:
        norm_images.append(normalize(image))

    return norm_images


# function to validate normalization of a single image
def is_valid_norm(norm_image):
    for px in norm_image:
        if 0 <= px <= 1:
            pass
        else:
            return False
    return True


# function to validate normalization of multiple images
def is_valid_norm_dataset(norm_images):
    for img in norm_images:
        if is_valid_norm(img):
            pass
        else:
            return False
    return True


# function to determine valid label
def is_valid_label(label):
    if label >= 0 and label <= 9:
        return True
    else:
        return False


# function to determine valid labels throughout the dataset
def is_valid_label_dataset(labels):
    for label in labels:
        if is_valid_label(label):
            return True
        else:
            return False


# one hot encoding function
def one_hot_encode(label):
    if is_valid_label(label):
        one_hot = []
        for i in range(10):
            if i == label:
                one_hot.append(1)
            else:
                one_hot.append(0)

        return one_hot
    else:
        return f"{label} is not valid!"


# one hot encode the label vectors of the complete dataset
def one_hot_encode_dataset(labels):
    one_hot_labels = []
    for label in labels:
        one_hot_labels.append(one_hot_encode(label))

    return one_hot_labels


# function to validate one_hot_encoding of a single label
def is_valid_encoding(one_hot_label):
    if len(one_hot_label) != 10 or count_nonzero(one_hot_label) != 1:
        return False
    else:
        return True


def is_valid_encoding_dataset(one_hot_labels):
    for label in one_hot_labels:
        if is_valid_encoding(label):
            pass
        else:
            return False

    return True


# one hot decode function for a single label
def one_hot_decode(label):
    dig = -1
    count = 0
    if len(label) != 10:
        return f"{label} is not valid!"

    for i in range(10):
        if label[i] == 1:
            dig = i
            count += 1

    if dig == -1 or count == 0 or count > 1:
        return f"{label} is not valid!"
    else:
        return dig


# test cases
def flatten_test():
    print("Executing test cases for flatten function...")
    time.sleep(3)
    print(flatten([[1]]))
    print(flatten([[1, 2], [3, 4]]))
    print(len(flatten(TEST_IMAGE)))


def vector_length_test():
    print("Executing test cases for vector length function...")
    time.sleep(3)
    print(vector_length(flatten(TEST_IMAGE)))


def count_nonzero_test():
    print("Executing test cases for count nonzero function...")
    time.sleep(3)
    print(count_nonzero(flatten(TEST_IMAGE)))


def normalize_test():
    print("Executing test cases for normalize function...")
    time.sleep(3)
    print(normalize([125, 255, 0]))
    print(normalize([0, 255, 128]))


def valid_label_test():
    print("Executing test cases for is valid label function...")
    time.sleep(3)
    print(is_valid_label(-1))
    print(is_valid_label(12))
    print(is_valid_label(100))
    print(is_valid_label(7))


def one_hot_encode_test():
    function_header("Executing test cases for one hot encode function")
    print(f"one_hot_encode(5) = {one_hot_encode(5)}")
    print(f"one_hot_encode(0) = {one_hot_encode(0)}")
    print(f"one_hot_encode(-7) = {one_hot_encode(-7)}")
    print(f"one_hot_encode(9) = {one_hot_encode(9)}")


def one_hot_decode_test():
    function_header("Executing test cases for one hot decode function")
    print(
        f"one_hot_decode([0, 0, 0, 1, 0, 0, 0, 0, 0, 0]) = {one_hot_decode([0, 0, 0, 1, 0, 0, 0, 0, 0, 0])}"
    )
    print(
        f"one_hot_decode([1, 0, 0, 0, 0, 0, 0, 0, 0, 0]) = {one_hot_decode([1, 0, 0, 0, 0, 0, 0, 0, 0, 0])}"
    )
    print(
        f"one_hot_decode([0, 0, 0, 0, 0, 0, 0, 0, 0, 1]) = {one_hot_decode([0, 0, 0, 0, 0, 0, 0, 0, 0, 1])}"
    )
    print(
        f"one_hot_decode([0, 0, 1, 0, 0, 0, 0, 0, 0, 1]) = {one_hot_decode([0, 0, 1, 0, 0, 0, 0, 0, 0, 1])}"
    )
    print(
        f"one_hot_decode([0, 0, 1, 0, 0, 0, 0, 0]) = {one_hot_decode([0, 0, 1, 0, 0, 0, 0, 0])}"
    )
    print(
        f"one_hot_decode([0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0]) = {one_hot_decode([0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0])}"
    )


if __name__ == "__main__":
    # flatten_test()
    # vector_length_test()
    # count_nonzero_test()
    # normalize_test()
    # valid_label_test()
    # one_hot_encode_test()
    one_hot_decode_test()
