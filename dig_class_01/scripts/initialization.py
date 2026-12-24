import math

from visual import function_header


# function to determine lower and upper bounds of xavier / glorot initialization
def xavier_uniform_bounds(nin, nout):
    nsum = nin + nout
    low = -math.sqrt(6 / nsum)
    high = -low
    return (low, high)


# initialize random weights using a normal distribution
def init_random_weights(nin, nout): ...


# initialize weights using Xavier Uniform initialization
def init_xavier(nin, nout):
    low, up = xavier_uniform_bounds(nin, nout)


# initialize weights using He Normal distribution
def init_he(nin, nout): ...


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


# Test cases;
def xavier_bounds_test():
    function_header("Executing test cases for the xavier uniform bounds function")
    print(f"For first layer: nin=784, nout=128 = ({xavier_uniform_bounds(784, 128)})")
    print(f"For second layer: nin=128, nout=10 = ({xavier_uniform_bounds(128, 10)})")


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
    # xavier_bounds_test()
    # init_zero_biases_layer_test()
    init_zero_biases_network_test()
