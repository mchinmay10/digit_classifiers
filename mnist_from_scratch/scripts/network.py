import pandas as pd
import numpy as np
from numpy.typing import NDArray

from visual import function_header, load_print, border_print_v1
from layers import DenseLayer_v3, DenseLayer_v4, DenseLayer_v5
from losses import mean_squared_error, categorical_cross_entropy
from matrix import scalar_mul, mat_add, mat_shape
from activations import (
    identity,
    der_identity,
    relu,
    der_relu,
    softmax,
    softmax_cce_gradient,
)
from initialization import init_w_and_b

train, val, test = pd.read_pickle("../data/preprocessed_mnist.pkl")


# First iteration of Network class representing a simple neural network
class Network_v1:
    def __init__(
        self,
        num_layers: int,
        layer_dims: list[int],
        weights: list[list[list[float]]],
        biases: list[float],
    ):
        self.num_layers = num_layers
        self.layer_dims = layer_dims
        self.weights = weights
        self.biases = biases

        self.intermediate_outs = []

        self.layers: list[DenseLayer_v3] = []
        for i in range(num_layers):
            self.layers.append(
                DenseLayer_v3(
                    layer_dims[i],
                    weights[i],
                    biases[i],
                )
            )

    def forward(
        self,
        x: list[float],
    ):
        int_out = x.copy()
        for layer in self.layers:
            int_out = layer.forward_out(int_out)
            # To check where this intermediate_outs array is getting utilised
            self.intermediate_outs.append(int_out)

        # Eventually int_out would be output of the last layer; hence output of the network
        return int_out

    def backward(self, target: list[float]):
        if len(target) != self.layer_dims[self.num_layers - 1]:
            return "Number of targets are not equal to number of neurons in the last / output layer!"
        else:
            for i in range(self.num_layers - 1, 0, -1):
                # Does the target acts as input to all neurons during a backprop pass ?
                # This is incorrect.
                self.layers[i].backprop(target)


# Independent iteration of Network version 2 corresponding to DenseLayer version 4
class Network_v2:

    def __init__(
        self,
        num_layers: int,
        neurons_in_each_layer: list[int],
        weights: list[list[list[float]]],
        biases_for_each_layer: list[list[float]],
    ):

        self.num_layers = num_layers
        self.neurons_in_each_layer = neurons_in_each_layer
        self.weights = weights
        self.biases_for_each_layer = biases_for_each_layer

        self.layers: list[DenseLayer_v4] = []
        for i in range(num_layers):
            self.layers.append(
                DenseLayer_v4(
                    neurons_in_each_layer[i],
                    weights[i],
                    biases_for_each_layer[i],
                )
            )

    def forward(
        self,
        x: list[float],
    ):
        intermediate_output = x.copy()
        for layer in self.layers:
            layer_out = layer.layer_forward(intermediate_output)
            intermediate_output = layer_out

        self.network_output = intermediate_output
        return self.network_output

    def loss_calc(
        self,
        target: list[float],
    ):
        self.loss = mean_squared_error(
            target,
            self.network_output,
        )

    def dloss_dnetwork_output(
        self,
        target: list[float],
    ):
        self.dloss_dn_outs: list[float] = []
        output_len = len(self.network_output)
        for i in range(output_len):
            # This depends on the error function used (derivative of loss function)
            diff = self.network_output[i] - target[i]
            self.dloss_dn_outs.append(2 * diff / output_len)

    def backprop(
        self,
        target: list[float],
    ):
        self.loss_calc(target)
        self.dloss_dnetwork_output(target)
        intermediate_ders = []
        for i in range(self.num_layers - 1, -1, -1):
            # print(f"in netowrk, layer no: {i}")
            # Output layer
            if i == self.num_layers - 1:
                intermediate_ders = self.layers[i].layer_backprop(self.dloss_dn_outs)
                continue
            # Other layers other than outer layer
            layer_out_rev = self.layers[i].layer_backprop(intermediate_ders)
            intermediate_ders = layer_out_rev

    def show_grads_loss_wrt_w_and_b(self):
        function_header(
            "Gradient of Loss w.r.t. weight and bias for each neuron (Analytical): "
        )
        for i in range(self.num_layers):
            neurons_i_layer = self.layers[i].neurons
            border_print_v1(f"Layer {i + 1}:")
            for j in range(len(neurons_i_layer)):
                border_print_v1(f"Neuron {j + 1}:")
                weights_j_neuron = neurons_i_layer[j].weights
                for k in range(len(weights_j_neuron)):
                    load_print(f"Weight {k + 1}: {neurons_i_layer[j].dloss_dw[k]}")
                load_print(f"Bias {j + 1}: {neurons_i_layer[j].dloss_db}")

    def calc_gradients_numerically(
        self,
        n_input: list[float],
        epsilon: float,
        target: list[float],
    ):
        function_header("Gradient of Loss w.r.t. weight for each neuron (Numerical): ")
        for i in range(self.num_layers):
            neurons_i_layer = self.layers[i].neurons
            border_print_v1(f"Layer {i + 1}:")
            for j in range(len(neurons_i_layer)):
                border_print_v1(f"Neuron {j + 1}:")
                weights_j_neuron = neurons_i_layer[j].weights
                for k in range(len(weights_j_neuron)):
                    neurons_i_layer[j].weights[k] += epsilon
                    self.forward(n_input)
                    self.loss_calc(target)
                    arg_1 = self.loss
                    neurons_i_layer[j].weights[k] -= 2 * epsilon
                    self.forward(n_input)
                    self.loss_calc(target)
                    arg_2 = self.loss
                    dloss_dw_k = (arg_1 - arg_2) / (2 * epsilon)
                    load_print(f"Weight {k + 1}: {dloss_dw_k}")
                    neurons_i_layer[j].weights[k] += epsilon

    def gradient_descent_step(self, learning_rate):
        for layer in self.layers:
            for neuron in layer.neurons:
                for i in range(len(neuron.weights)):
                    neuron.weights[i] -= learning_rate * neuron.dloss_dw[i]
                neuron.bias -= learning_rate * neuron.dloss_db


# to design Network version 3 corresponding to Denselayer version 5 (layer represented as matrix)
class Network_v3:

    def __init__(
        self,
        num_layers: int,
        weights: list[list[list[float]]],
        biases: list[list[float]],
        activations,
        der_activations,
    ):
        self.num_layers = num_layers
        self.weights = weights
        self.biases = biases
        self.activations = activations
        self.der_activations = der_activations

        self.layers: list[DenseLayer_v5] = []
        for i in range(num_layers):
            self.layers.append(
                DenseLayer_v5(weights[i], biases[i], activations[i], der_activations[i])
            )

    def forward(self, x: list[list[float]]):
        inter_x = x.copy()
        for layer in self.layers:
            layer_out = layer.layer_forward(inter_x)
            inter_x = layer_out

        self.net_out = inter_x
        return self.net_out

    # I suspect that this isn't needed if we are directly working with loss derivatives
    def loss_calc(
        self,
        target: list[float],
    ):
        self.loss = mean_squared_error(
            target,
            self.net_out[0],
        )

    def dL_dnet_out_calc(
        self,
        target: list[float],
    ):
        self.dL_dnet_outs: list[list[float]] = []
        output_len = len(self.net_out[0])
        temp: list[float] = []
        for i in range(output_len):
            # This depends on the error function used (derivative of the loss function)
            diff = self.net_out[0][i] - target[i]
            temp.append(2 * diff / output_len)
        self.dL_dnet_outs.append(temp)

    def backprop(
        self,
        target: list[float],
    ):
        self.loss_calc(target)
        self.dL_dnet_out_calc(target)
        inter_derivs = []
        for i in range(self.num_layers - 1, -1, -1):
            # Output layer
            if i == self.num_layers - 1:
                inter_derivs = self.layers[i].layer_backprop(self.dL_dnet_outs)
            else:
                # Layers other than the output layer
                layer_out_rev = self.layers[i].layer_backprop(inter_derivs)
                inter_derivs = layer_out_rev

    def gradient_descent_step(self, alpha):
        for layer in self.layers:
            layer.weights = mat_add(layer.weights, scalar_mul(layer.dL_dw, -alpha))
            layer.bias = mat_add(layer.bias, scalar_mul(layer.dL_db, -alpha))

    def show_dL_dw_and_dL_db(self):
        function_header(
            "Gradient of Loss w.r.t. weight and bias for each neuron (Analytical):"
        )
        for i in range(self.num_layers):
            border_print_v1(f"Layer {i + 1}:")
            load_print(f"dL_dw: {self.layers[i].dL_dw}")
            load_print(f"dL_db: {self.layers[i].dL_db}")


# A child class of Network v3 that incorporates logits, softmax and categorical cross entropy loss
class Network_v4(Network_v3):

    def network_fwd_debug(self):
        border_print_v1("Intermediate activated output shapes of layers of the network")
        for layer in self.layers:
            layer.layer_fwd_debug()

    # I suspect that this isn't needed if we are directly working with loss derivatives
    def loss_calc(self, target: list[float]):
        self.loss = categorical_cross_entropy(target, self.net_out[0])

    def dL_dnet_out_calc_from_logits(self, target: list[float]):
        self.loss_calc(target)
        self.dL_dactivation_args_from_logits = softmax_cce_gradient(
            target, self.net_out[0]
        )
        self.dL_dactivation_args_from_logits = [self.dL_dactivation_args_from_logits]

    def backprop(self, target: list[float]):
        self.dL_dnet_out_calc_from_logits(target)
        inter_derivs = []
        for i in range(self.num_layers - 1, -1, -1):
            # Output layer
            if i == self.num_layers - 1:
                inter_derivs = self.layers[i].layer_backprop_from_logits(
                    self.dL_dactivation_args_from_logits
                )
            else:
                # Layers other than the output layer
                layer_out_rev = self.layers[i].layer_backprop(inter_derivs)
                inter_derivs = layer_out_rev

    def network_backprop_debug(self):
        border_print_v1("Softmax-CCE Gradient")
        print(
            f"dL_dactivation_args_from_logits = {self.dL_dactivation_args_from_logits}"
        )
        border_print_v1("Backprop props shapes for each layer")
        for layer in self.layers:
            layer.layer_bwd_debug()

    def calc_gradients_numerically(self, x, epsilon: float, target):
        function_header("Gradient of Loss w.r.t. weight for each neuron (Numerical): ")
        self.numerical_dL_dw = []
        for i in range(self.num_layers):
            neurons_i_layer = self.layers[i].weights
            layer_dL_dw = []
            for j in range(len(neurons_i_layer)):
                weights_j_neuron = neurons_i_layer[j]
                neuron_dL_dw = []
                for k in range(len(weights_j_neuron)):
                    neurons_i_layer[j][k] += epsilon
                    self.forward(x)
                    self.loss_calc(target)
                    arg_1 = self.loss
                    neurons_i_layer[j][k] -= 2 * epsilon
                    self.forward(x)
                    self.loss_calc(target)
                    arg_2 = self.loss
                    dL_dw = (arg_1 - arg_2) / (2 * epsilon)
                    neurons_i_layer[j][k] += epsilon
                    neuron_dL_dw.append(dL_dw)
                layer_dL_dw.append(neuron_dL_dw)
            self.numerical_dL_dw.append(layer_dL_dw)

        # TODO: implement a switch for more verbose debug output
        """
        print(
            f"Numerical Gradients of loss w.r.t w for whole network = {self.numerical_dL_dw}"
        )
        """

    def calc_gradient_analytically(self):
        function_header("Gradient of Loss w.r.t. weight for each neuron (Analytical):")
        self.analytical_dL_dw = []
        for i in range(self.num_layers):
            self.analytical_dL_dw.append(self.layers[i].dL_dw)

        # TODO: implement a switch for a more verbose debug output
        """
        print(
            f"Analytical Grads of loss w.r.t. w for whole network = {self.analytical_dL_dw}"
        )
        """

    def compare_analytical_and_numerical_dL_dw(self):
        tolerance = 1e-5
        if len(self.numerical_dL_dw) == len(self.analytical_dL_dw):
            print("✅ First Dimension matching")
            first = len(self.numerical_dL_dw)
        else:
            print("❌ First Dimension not matching")

        if len(self.numerical_dL_dw[0]) == len(self.analytical_dL_dw[0]):
            print("✅ Second Dimension matching")
            second = len(self.numerical_dL_dw)
        else:
            print("❌ Second Dimension not matching")

        if len(self.numerical_dL_dw[0][0]) == len(self.analytical_dL_dw[0][0]):
            print("✅ Third Dimension matching")
            third = len(self.numerical_dL_dw)
        else:
            print("❌ Third Dimension not matching")

        passed = 0
        for i in range(first):
            for j in range(second):
                for k in range(third):
                    if (
                        abs(
                            self.numerical_dL_dw[i][j][k]
                            - self.analytical_dL_dw[i][j][k]
                        )
                        < tolerance
                    ):
                        passed = 1
                    else:
                        passed = 0

        if passed == 1:
            print("✅ Final comparison passed!")
        else:
            print("❌ Final comparision failed!")


def compare_analytical_numerical_grads():
    function_header("Compare Analytical and Numerical Gradients for Network v2")
    num_layers = 2
    neurons_in_each_layer = [2, 1]
    weights = [[[1.0, 1.0], [1.0, 1.0]], [[1.0, 1.0]]]
    biases_for_each_layer = [[0.5, 0.5], [0.2]]
    network = Network_v2(
        num_layers,
        neurons_in_each_layer,
        weights,
        biases_for_each_layer,
    )
    n_input = [1.0, 1.0]
    target = [0.5]
    epsilon = 0.001
    load_print("Forward pass started...")
    network.forward(n_input)
    load_print("Forward pass finished. Proceeding with backprop...")
    network.backprop(target)
    load_print("Backprop finished...")
    border_print_v1("Analytical Gradients:")
    network.show_grads_loss_wrt_w_and_b()
    border_print_v1("Numerical Gradients:")
    network.calc_gradients_numerically(n_input, epsilon, target)


def show_analytical_grads_for_network_v3():
    function_header("Show Analytical Gradients for Network v3")
    num_layers = 2
    weights = [[[1.0, 1.0], [1.0, 1.0]], [[1.0, 1.0]]]
    biases = [[0.5, 0.5], [0.2]]
    activations = [identity, identity]
    der_activations = [
        der_identity,
        der_identity,
    ]
    network = Network_v3(num_layers, weights, biases, activations, der_activations)
    x = [[1.0, 1.0]]
    target = [0.5]
    load_print("Forward pass started...")
    network.forward(x)
    load_print("Forward pass finished. Proceeding with backprop...")
    network.backprop(target)
    load_print("Backprop finished.")
    border_print_v1("Analytical Gradients:")
    network.show_dL_dw_and_dL_db()


def show_analytical_grads_for_network_v4_with_softmax():
    function_header("Show Analytical Gradient for Network v4 with Softmax for logits")
    nlayers = 2
    weights = [
        [[1.5, 6.7, 4.2], [4.9, 3.2, 7.1], [0.5, 6.3, 4.7], [1.8, 3.4, 5.8]],
        [[5.5, 6.9, 2.8, 3.3], [0.9, 8.5, 3.3, 4.9], [1.2, 4.2, 5.3, 6.4]],
    ]
    biases = [[4.3, 0.5, 0.9, 5.1], [3.2, 1.1, 2.2]]
    activations = [relu, softmax]
    der_activations = [der_relu, softmax_cce_gradient]
    n = Network_v4(nlayers, weights, biases, activations, der_activations)
    x = [[1.5, 1.0, 2.0]]
    y = [0.0, 1.0, 0.0]
    load_print("Forward pass started...")
    n.forward(x)
    load_print("Forward pass finished. Proceeding with backprop...")
    n.backprop(y)
    load_print("Backprop finished.")
    border_print_v1("Analytical Gradients:")
    n.show_dL_dw_and_dL_db()


def compare_numerical_and_analytical_grads_for_network_v4():
    function_header(
        "Compare Numerical and Analytical Grads for Network v4 with Softmax for logits"
    )
    nlayers = 2
    weights = [
        [[1.5, 6.7, 4.2], [4.9, 3.2, 7.1], [0.5, 6.3, 4.7], [1.8, 3.4, 5.8]],
        [[5.5, 6.9, 2.8, 3.3], [0.9, 8.5, 3.3, 4.9], [1.2, 4.2, 5.3, 6.4]],
    ]
    biases = [[4.3, 0.5, 0.9, 5.1], [3.2, 1.1, 2.2]]
    activations = [relu, softmax]
    der_activations = [der_relu, softmax_cce_gradient]
    n = Network_v4(nlayers, weights, biases, activations, der_activations)
    x = [[1.5, 1.0, 2.0]]
    y = [0.0, 1.0, 0.0]
    epsilon = 1e-5
    load_print("Forward pass started...")
    n.forward(x)
    load_print("Forward pass finished. Start with backprop...")
    n.backprop(y)
    load_print("Backprop finished. Calculating analytical grads...")
    n.calc_gradient_analytically()
    load_print("Analytical grads calculated. Calculating numerical grads...")
    n.calc_gradients_numerically(x, epsilon, y)
    load_print("Numerical grads calculated. Comparing them now!")
    n.compare_analytical_and_numerical_dL_dw()


def simulate_symmetry_problem():
    function_header(
        "Simulating Symmetry problem in the case of weights and bias initialization"
    )
    nlayers = 1
    weights = [[[0.0, 0.0], [0.0, 0.0], [0.0, 0.0]]]
    biases = [[0.0, 0.0, 0.0]]
    activations = [identity, identity]
    der_activations = [
        der_identity,
        der_identity,
    ]
    n = Network_v3(nlayers, weights, biases, activations, der_activations)
    x = [[0.74, 0.32]]
    y = [0.5, 0.5, 0.5]
    load_print("Forward pass started...")
    n.forward(x)
    load_print("Forward pass finished. Proceeding with backprop...")
    n.backprop(y)
    load_print("Backprop finished.")
    border_print_v1("Analytical Gradients")
    n.show_dL_dw_and_dL_db()


# Test cases
def network_v1_forward_test():
    function_header("Executing test cases for network v1 forward pass")
    weights = [[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]]
    biases = [0.0]
    x = [7.0, 8.0, 9.0]
    n = Network_v1(1, [2], weights, biases)
    load_print(f"Network output: {n.forward(x)}")


def network_v4_forward_test():
    function_header("Executing test cases for network v4 forward pass")
    nlayers = 2
    weights = [[[1.0, 2.0, 3.0], [4.0, -5.0, -6.0]], [[-3.0, 6.0]]]
    biases = [[0.0, 0.0], [0.0]]
    activations = [relu, softmax]
    der_activations = [der_relu, softmax_cce_gradient]
    n = Network_v4(nlayers, weights, biases, activations, der_activations)
    x = [[7.0, 8.0, 9.0]]
    load_print("Starting forward pass...")
    n.forward(x)
    load_print("Forward pass finished. Printing deets...")
    n.network_fwd_debug()


def network_v4_epoch_real_mnist_sample_test():
    function_header(
        "Executing test cases for network v4 forward pass using a real mnist training sample"
    )
    nlayers = 2
    l1_w_and_b, l2_w_and_b = init_w_and_b((784, 128), (128, 10))
    l1_weights, l1_biases = l1_w_and_b
    l2_weights, l2_biases = l2_w_and_b
    weights = [l1_weights, l2_weights]
    mod_weights = [w.tolist() for w in weights]
    biases = [l1_biases, l2_biases]
    activations = [relu, softmax]
    der_activations = [der_relu, softmax_cce_gradient]
    n = Network_v4(nlayers, mod_weights, biases, activations, der_activations)
    x_train, y_train = train
    x = x_train[0]
    x = [x]
    y = y_train[0]
    load_print("Starting forward pass...")
    n.forward(x)
    load_print("Forward pass finished. Printing forward pass deets...")
    n.network_fwd_debug()
    load_print("Starting backprop...")
    n.backprop(y)
    load_print("Backprop finished. Printing backprop deets...")
    n.network_backprop_debug()


if __name__ == "__main__":
    # network_v1_forward_test()
    # compare_analytical_numerical_grads()
    # show_analytical_grads_for_network_v3()
    # show_analytical_grads_for_network_v4_with_softmax()
    # simulate_symmetry_problem()
    # network_v4_forward_test()
    # network_v4_epoch_real_mnist_sample_test()
    compare_numerical_and_analytical_grads_for_network_v4()
