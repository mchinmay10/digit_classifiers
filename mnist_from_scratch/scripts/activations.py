import time
import math
import matplotlib.pyplot as plt
import numpy as np

from visual import function_header
from matrix import mat_transpose


# Identity Activation Function
# Identity function for a single input
def identity_single(x: float) -> float:
    return x


# Identity function for an array
def identity_arr(nums: list[float]) -> list[float]:
    iden_arr = []
    for x in nums:
        iden_arr.append(identity_single(x))

    return iden_arr


# Final combined Identity function
def identity(input) -> list[float] | float:
    if type(input) != list:
        return identity_single(input)
    else:
        return identity_arr(input)


# Derivative of Identity function
def der_identity(input) -> float | list[float] | list[list[float]]:
    # To check if input is an array
    if type(input) == list:
        # To check if input is a matrix
        if type(input[0]) == list:
            ret_val = []
            for _ in range(len(input)):
                temp = []
                for _ in range(len(input[0])):
                    temp.append(1.0)
                ret_val.append(temp)
            return ret_val
        else:
            ret_val = []
            for _ in range(len(input)):
                ret_val.append(1.0)
            return ret_val
    else:
        return 1.0


# Step Activation Function
# Step function for a single input
def step_single(x):
    if x > 0:
        return 1
    else:
        return 0


# Step function for an array
def step_arr(nums):
    step_array = []
    for x in nums:
        step_array.append(step_single(x))

    return step_array


# Final combined Step function
def step(input):
    if type(input) != list:
        return step_single(input)
    else:
        return step_arr(input)


# TODO: Derivative of the step function


# Sigmoid Identity Function
# Sigmoid function for a single input
def sigmoid_single(x: int | float):
    return 1 / (1 + math.exp(-x))


# Sigmoid function for an array
def sigmoid_arr(nums):
    sig_array = []
    for x in nums:
        sig_array.append(sigmoid_single(x))

    return sig_array


# Final combined Sigmoid function
def sigmoid(input):
    if type(input) != list:
        return sigmoid_single(input)
    else:
        return sigmoid_arr(input)


# Derivative of the sigmoid function
def der_sigmoid(input) -> float | list[float] | list[list[float]]:
    # To check whether input is an array
    if type(input) == list:
        # To check whether input is a matrix
        if type(input[0]) == list:
            ret_val = []
            rows = len(input)
            cols = len(input[0])
            for i in range(rows):
                temp = []
                for j in range(cols):
                    val = sigmoid_single(input[i][j]) * (
                        1 - sigmoid_single(input[i][j])
                    )
                    temp.append(val)
                ret_val.append(temp)
            return ret_val
        else:
            ret_val = []
            for i in range(len(input)):
                val = sigmoid_single(input[i]) * (1 - sigmoid_single(input[i]))
                ret_val.append(val)
            return ret_val
    else:
        val = sigmoid_single(input) * (1 - sigmoid_single(input))
        return val


# generate a graph of sigmoid function over a range of inputs
def generate_sigmoid_plot(nums):
    x = np.array(nums)
    y = sigmoid(nums)

    plt.figure(figsize=(15, 15))

    plt.plot(x, y, color="blue", linestyle="-")

    plt.title("Sigmoid Function", fontsize=14, fontweight="bold")
    plt.xlabel("x", fontsize=12)
    plt.ylabel("sigmoid(x)", fontsize=12)
    plt.grid(True, alpha=0.6)

    plt.show()


# Rectified Linear Unit Function
# Rectified Linear Unit Function for a single input
def relu_single(x: float) -> float:
    if x > 0.0:
        return x
    else:
        return 0.0


# Rectified Linear Unit function for an array
def relu_arr(nums: list[float]) -> list[float]:
    relu_array = []
    for x in nums:
        relu_array.append(relu_single(x))

    return relu_array


# Final combined Rectified Linear Unit Function
def relu(input) -> list[list[float]] | list[float] | float:
    # To check whether input is an array
    if type(input) == list:
        # To check whether input is a matrix
        if type(input[0]) == list:
            ret_val = []
            for ele in input:
                ret_val.append(relu_arr(ele))
            return ret_val
        else:
            return relu_arr(input)
    else:
        return relu_single(input)


# Derivative of Rectified Linear Unit function for a single input
def der_relu_single(input: float) -> float:
    if input > 0.0:
        return 1.0
    else:
        return 0.0


# Final combined derivative of the Rectified Linear Unit
def der_relu(input):
    # To check if input is an array
    if type(input) == list:
        # To check if input is a matrix
        if type(input[0]) == list:
            ret_val = []
            for i in range(len(input)):
                temp = []
                for j in range(len(input[0])):
                    temp.append(der_relu_single(input[i][j]))
                ret_val.append(temp)
            return ret_val
        else:
            ret_val = []
            for i in range(len(input)):
                ret_val.append(der_relu_single(input[i]))
            return ret_val
    else:
        return der_relu_single(input)


# the softmax activation function for multiclass classification
def softmax(logits):
    exp_logits = []
    max_logit = np.max(logits)
    for logit in logits:
        exp_logits.append(np.exp(logit - max_logit))
    sum_exp_logits = 0
    for logit in exp_logits:
        sum_exp_logits += logit
    for i in range(len(exp_logits)):
        exp_logits[i] /= sum_exp_logits

    return exp_logits


def softmax_matrix(logits):
    # logits shape should be(batch_size, num_classes)
    exp_logits = []
    for logit in logits:
        exp_logits.append(softmax(logit))
    return exp_logits


# the combined derivative calculation of softmax + cce
def softmax_cce_gradient(targets, predictions):
    grad = []
    for target, prediction in zip(targets, predictions):
        grad.append(prediction - target)

    return grad


# Test cases
def identity_test():
    function_header(f"Executing test cases for identity function...")
    print(f"identity([[41.0, 60.0]]) = {identity([[41.0], [60.0]])}")


def step_test():
    print(f"Executing test cases for step function...")
    time.sleep(3)
    print(f"step(0.1) = {step(0.1)}")
    print(f"step(-2) = {step(-2)}")


def generate_sigmoid_plot_test():
    print(f"Executing test cases for sigmoid plot function...")
    time.sleep(3)
    generate_sigmoid_plot([-10, -5, -2, -1, 0, 1, 2, 5, 10])
    generate_sigmoid_plot([x for x in range(-10, 10)])


def der_identity_test():
    function_header("Executing test cases for the Derivative of Identity function")
    print(f"der_identity(4.5) = {der_identity(4.5)}")
    print(f"der_identity([3.8, 6.7, 0.0]) = {der_identity([3.8, 4.7, 0.0])}")
    print(
        f"der_identity([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]]) = {der_identity([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]])}"
    )


def der_sigmoid_test():
    function_header("Executing test cases for the Derivative of Sigmoid function")
    print(f"der_sigmoid(4.5) = {der_sigmoid(4.5)}")
    print(f"der_sigmoid([3.8, 6.7, 0.0]) = {der_sigmoid([3.8, 4.7, 0.0])}")
    print(
        f"der_sigmoid([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]]) = {der_sigmoid([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]])}"
    )


def der_relu_test():
    function_header(
        "Executing test cases for the Derivative of rectified linear unit function"
    )
    print(f"der_relu(6.7) = {der_relu(6.7)}")
    print(f"der_relu([3.8, 4.5, 0.0]) = {der_relu([3.8, 4.5, 0.0])}")
    print(
        f"der_relu([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]]) = {der_relu([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]])}"
    )


def softmax_test():
    function_header("Executing test cases for the Softmax activation function")
    print(f"softmax([2.0, 1.0, 0.1]) = {softmax([2.0, 1.0, 0.1])}")
    print(f"softmax([1000, 1001, 1002]) = {softmax([1000, 1001, 1002])}")
    print(f"softmax([0, 0, 0]) = {softmax([0, 0, 0])}")


def softmax_cce_grad_test():
    function_header("Executing test cases for the Softmax CCE Gradient function")
    targets = [0, 0, 1, 0, 0]
    predictions = [0.05, 0.10, 0.70, 0.05, 0.10]
    grads = softmax_cce_gradient(targets, predictions)
    print(f"Grads for Targets: {targets}, Predictions: {predictions} = {grads}")
    print(f"Sum of Grads = {sum(grads)}")


if __name__ == "__main__":
    function_header("Running test cases for the activations.py file")
    # step_test()
    # generate_sigmoid_plot_test()
    # identity_test()
    # der_identity_test()
    # der_sigmoid_test()
    der_relu_test()
    # softmax_test()
    # softmax_cce_grad_test()
