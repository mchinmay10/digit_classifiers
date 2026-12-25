import math
import numpy as np

from visual import function_header, border_print_v1


# function to determine lower and upper bounds of xavier / glorot uniform initialization
def xavier_uniform_bounds(nin, nout):
    nsum = nin + nout
    low = -math.sqrt(6 / nsum)
    high = math.sqrt(6 / nsum)
    return (low, high)


# function to determine the lower and upper bounds of He normal initialization
def he_normal_params(nin):
    mean = 0
    std = math.sqrt(2 / nin)
    return (mean, std)


# function to determine the lower and upper bounds of He uniform intialization
def he_uniform_bounds(nin):
    low = -math.sqrt(6 / nin)
    high = math.sqrt(6 / nin)
    return (low, high)


# initialize random weights using a normal distribution
def init_random_weights(nin, nout, mean: float = 0.0, std_dev: float = 1.0):
    return np.random.normal(
        mean,
        std_dev,
        (nout, nin),
    )


# initialize weights using Xavier Uniform initialization
def init_xavier_weights(nin, nout):
    low, up = xavier_uniform_bounds(nin, nout)
    return np.random.uniform(low, up, (nout, nin))


# initialize weights using He Normal distribution
def init_he_normal_weights(nin, nout):
    mean, std = he_normal_params(nin)
    return np.random.normal(mean, std, (nout, nin))


# initialize weights using He uniform distribution
def init_he_uniform_weights(nin, nout):
    low, high = he_uniform_bounds(nin)
    return np.random.uniform(low, high, (nout, nin))


# initialize zero biases for a single layer
def init_zero_biases_layer(nout):
    biases = []
    for _ in range(nout):
        biases.append(0.0)
    return biases


# initialize zero biases for a network
def init_zero_biases_network(nouts):
    biases = []
    for nout in nouts:
        temp = []
        for _ in range(nout):
            temp.append(0.0)
        biases.append(temp)
    return biases


def weights_stats(weights):
    print(f"Weights = {weights}")
    print(f"Shape of weights = {weights.shape}")
    print(f"Min: {np.min(weights)}")
    print(f"Max: {np.max(weights)}")
    print(f"Mean: {np.mean(weights)}")
    print(f"Std: {np.std(weights)}")


# Test cases:
def xavier_bounds_test():
    function_header("Executing test cases for the xavier uniform bounds function")
    print(f"For first layer: nin=784, nout=128 = ({xavier_uniform_bounds(784, 128)})")
    print(f"For second layer: nin=128, nout=10 = ({xavier_uniform_bounds(128, 10)})")


def init_random_weights_test():
    function_header("Executing test cases for initiate random weights function")
    border_print_v1("Init stats for layer with nin=784, nout=128")
    l1_weights = init_random_weights(784, 128, 0.0, 1.0)
    weights_stats(l1_weights)
    border_print_v1("Init stats for layer with nin=128, nout=128")
    l2_weights = init_random_weights(128, 10, 0.0, 1.0)
    weights_stats(l2_weights)


def init_xavier_weights_test():
    function_header("Executing test cases for initiate xavier uniform ")
    border_print_v1("Weight stats for layer with nin=784, nout=128")
    l1_weights = init_xavier_weights(784, 128)
    weights_stats(l1_weights)
    border_print_v1("Weight stats for layer with nin=128, nout=128")
    l2_weights = init_xavier_weights(128, 10)
    weights_stats(l2_weights)


def init_he_normal_weights_test():
    function_header("Executing test cases for initiate he normal weights")
    border_print_v1("Weight stats for layer with nin=784, nout=128")
    l1_weights = init_he_normal_weights(784, 128)
    weights_stats(l1_weights)
    border_print_v1("Weight stats for layer with nin=128, nout=10")
    l2_weights = init_he_normal_weights(128, 10)
    weights_stats(l2_weights)


def init_he_uniform_weights_test():
    function_header("Executing test cases for initiate he uniform weights")
    border_print_v1("Weight stats for layer with nin=784, nout=128")
    l1_weights = init_he_uniform_weights(784, 128)
    weights_stats(l1_weights)
    border_print_v1("Weight stats for layer with nin=128, nout=10")
    l2_weights = init_he_uniform_weights(128, 10)
    weights_stats(l2_weights)


def init_zero_biases_layer_test():
    function_header("Executing test cases for the init zero biases layer function")
    print(f"Biases for layer with 3 neurons: {init_zero_biases_layer(3)}")
    print(f"Biases for layer with 0 neurons: {init_zero_biases_layer(0)}")
    print(f"Biases for layer with 128 neurons: {init_zero_biases_layer(128)}")


def init_zero_biases_network_test():
    function_header("Executing test cases for the init zero biases network function")
    print(
        f"Biases for network with 1 hidden layer: {init_zero_biases_network([128, 10])}"
    )


if __name__ == "__main__":
    # init_random_weights_test()
    # init_xavier_weights_test()
    init_he_normal_weights_test()
    init_he_uniform_weights_test()
    # xavier_bounds_test()
    # init_zero_biases_layer_test()
    # init_zero_biases_network_test()
