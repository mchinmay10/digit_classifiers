"""
Contains following Class methods:
class Neuron:
1. forward

class Neuron_v2:
1.forward
2.backprop
3.view_props

class Neuron_v3:
1. forward
2. calc_loss
3. back_prop

class Neuron_v4:
1. forward_calc
2. backprop_calc

class DenseLayer_v1:
1. layer_forward

class DenseLayer_v2:
1. layer_forward
2. layer_forward_debug

class DenseLayer_v2_2:
1. forward
2. forward_out
3. layer_output
4. backprop

class DenseLayer_v3:
1. backprop
2. backward_out
3. back_layer_output

class DenseLayer_v4:
1. layer_forward
2. layer_backprop

class DenseLayer_v5:
1. layer_forward
2. layer_fwd_debug
3. design_douts_by_dins
4. layer_backprop

Contains the following functions
1. compare_with_numerical_gradient
2. layer_as_matrix

Test cases:
1. neuron_forward_test
2. neuron_v2_forward_test
3. ten_neuron_fwd_test
4. dense_layer_v1_forward_test
5. dense_layer_v2_forward_test
6. dense_layer_v2_2_forward_test
7. dense_layer_v5_forward_test
"""

import time
import random
from vector import dot
from matrix import mat_shape, mat_transpose, mat_mul, mat_add, hadamard_product
from activations import identity_single, identity, sigmoid, der_identity
from losses import squared_error
from visual import function_header, load_print, border_print_v1


# A Neuron is the basic computation unit of a Neural Network
class Neuron:

    def __init__(
        self,
        weights: list[float],
        bias: float,
        activation=sigmoid,
    ):
        self.weights = weights
        self.bias = bias
        self.activation = activation

    def forward(self, x) -> float | str:
        dot_product = dot(self.weights, x)
        if type(dot_product) == float:
            return self.activation(dot_product + self.bias)
        else:
            return f"Invalid input {x}"


# Designing the second version of a Neuron
class Neuron_v2:

    def __init__(
        self,
        weights: list[float],
        bias: float,
    ):
        self.weights = weights
        self.bias = bias
        self.activation = identity_single

        self.fwd = 0
        self.bwd = 0

    def forward(
        self,
        x: list[float],
    ) -> None | str:

        self.fwd = 1
        self.x = x
        self.z = dot(self.weights, x)
        if type(self.z) == float:
            self.a = self.activation(self.z + self.bias)
            self.loss = self.a**2
        else:
            return f"Invalid input {x}"

    def backprop(self):
        if self.fwd == 0:
            print("Please peform forward pass first!")
        else:
            self.bwd = 1
            self.dloss_da = 2 * self.a
            self.da_dz = 1
            self.da_db = 1
            self.dz_dw = self.x.copy()
            self.dloss_db = self.dloss_da * self.da_db
            self.dloss_dw = []
            for der in self.dz_dw:
                self.dloss_dw.append(self.dloss_da * self.da_dz * der)

    def view_props(self):
        if self.fwd == 0:
            print("Please perform forward pass first!")
        else:
            border_print_v1("Forward propagation:")
            load_print(f"x:       {self.x}")
            load_print(f"weights: {self.weights}")
            load_print(f"bias:    {self.bias}")
            load_print(f"z:       {self.z}")
            load_print(f"a:       {self.a}")
            load_print(f"Loss:    {self.loss}")
            if self.bwd == 0:
                print("Please perform backward pass first!")
            else:
                border_print_v1("Backward propagation:")
                load_print(f"Δloss / Δa = {self.dloss_da}")
                load_print(f"Δa / Δz =    {self.da_dz}")
                load_print(f"Δz / Δw =    {self.dz_dw}")
                load_print("Δloss / Δw =  (Δz / Δw) * (Δa / Δz) * (Δloss / Δa)")
                load_print(f"Δloss / Δw = {self.dloss_dw}")
                load_print(f"Δloss / Δb = {self.dloss_db}")


# Third iteration of Neuron fixing the loss calculation
class Neuron_v3(Neuron_v2):

    # Just calculates the forward prop intermediate values
    def forward(
        self,
        x: list[float],
    ) -> None | str:

        self.fwd = 1
        self.x = x
        self.z = dot(self.weights, x)
        if type(self.z) == float:
            self.a = self.activation(self.z + self.bias)
        else:
            return f"Invalid input {x}"

    def calc_loss(
        self,
        target,
    ):
        self.loss = squared_error(target, self.a)

    # Just calculates the back prop intermediate values
    def backprop(
        self,
        target,
    ):
        if self.fwd == 0:
            print("Please perform forward pass first!")
        else:
            self.bwd = 1
            self.calc_loss(target)
            self.dloss_da = 2 * (self.a - target)
            self.da_dz = 1
            self.da_db = 1
            self.dz_dw = self.x.copy()
            self.dz_dx = self.weights.copy()
            self.dloss_db = self.dloss_da * self.da_db
            self.dloss_dw = []
            self.dloss_dx = []
            for der in self.dz_dw:
                self.dloss_dw.append(self.dloss_da * self.da_dz * der)
            for der in self.dz_dx:
                self.dloss_dx.append(self.dloss_da * self.da_dz * der)


# Designing Neuron_v4 from scratch (to fix inheritance later)
class Neuron_v4:

    def __init__(
        self,
        weights: list[float],
        bias: float,
    ):
        self.weights = weights
        self.bias = bias
        self.activation = identity_single
        self.der_activation = der_identity

        self.fwd = 0
        self.bwd = 0

    def forward_calc(
        self,
        x: list[float],
    ) -> None | str:

        self.fwd = 1
        self.x = x
        self.z = dot(self.weights, x)
        if type(self.z) == float:
            self.activation_args = self.z + self.bias
            self.a = self.activation(self.activation_args)
        else:
            return f"Invalid input {x}"

    def backprop_calc(
        self,
        dloss_da,
    ):

        if self.fwd == 0:
            print("Please perform forward pass first!")
        else:
            # The following depends on the activation function used. (Derivative of the activation functions in the forward direction)
            # print(f"reached...")
            self.bwd = 1
            self.dloss_da = dloss_da
            self.da_dz = self.der_activation(self.activation_args)
            self.da_db = self.der_activation(self.activation_args)
            self.dz_dw = self.x.copy()
            self.dz_dx = self.weights.copy()
            self.dloss_db = self.dloss_da * self.da_db
            self.dloss_dw = []
            self.dloss_dx = []
            for der in self.dz_dw:
                self.dloss_dw.append(self.dloss_da * self.da_dz * der)
            for der in self.dz_dx:
                self.dloss_dx.append(self.dloss_da * self.da_dz * der)


# Denselayer is a fully connected layer of neurons
class DenseLayer_v1:

    def __init__(self, neurons: list[Neuron]):
        self.neurons = neurons

    def layer_forward(self, x):
        output = []
        for neuron in self.neurons:
            output.append(neuron.forward(x))

        return output


# A more robust version of the Denselayer class
class DenseLayer_v2:

    def __init__(
        self,
        num_neurons: int,
        weight_matrix: list[list[float]],
        bias: float,
    ):
        self.num_neurons = num_neurons
        self.weight_matrix = weight_matrix
        self.bias = bias

        self.neurons: list[Neuron] = []
        for i in range(num_neurons):
            self.neurons.append(Neuron(weight_matrix[i], bias))

    def layer_forward(self, x):
        activ_output = []
        for neuron in self.neurons:
            activ_output.append(neuron.forward(x))

        return activ_output

    def layer_forward_debug(self, x):
        print(f"Input vector: {x}")
        for i in range(self.num_neurons):
            print(f"----For Neuron {i+1}----")
            print(f"Weights: {self.weight_matrix[i]}")
            print(f"Weighted Sum: {dot(x, self.weight_matrix[i])}")
        print(f"Value of Bias: {self.bias}")
        activ_output = self.layer_forward(x)
        print(f"Activation output: {activ_output}")

        return activ_output


# Second version's second iteration of Denselayer class including back propagation
# To add seperate function for "returning" and "printing" backprop props.
class DenseLayer_v2_2:

    def __init__(
        self,
        size: int,
        weights: list[list[float]],
        bias: float,
    ):
        self.size = size
        self.weights = weights
        self.bias = bias

        self.neurons: list[Neuron_v2] = []
        for i in range(size):
            self.neurons.append(Neuron_v2(weights[i], bias))

    # Perform forward prop - forward prop stage 1
    def forward(self, x: list[float]):
        for neuron in self.neurons:
            neuron.forward(x)

    # Returns the layer output for the next layer - forward prop stage 2
    def forward_out(self, x: list[float]):
        self.forward(x)
        fwd_out = []
        for neuron in self.neurons:
            fwd_out.append(neuron.a)
        return fwd_out

    # Prints the layer output - forward prop stage 3
    def layer_output(self):
        border_print_v1("Layer Output:")
        for neuron in self.neurons:
            load_print(f"{neuron.a}")

    def backprop(self):
        for neuron in self.neurons:
            neuron.backprop()


# Third version of DenseLayer corresponding to third version of Neuron
class DenseLayer_v3(DenseLayer_v2_2):

    def __init__(
        self,
        size: int,
        weights: list[list[float]],
        bias: float,
    ):
        self.size = size
        self.weights = weights
        self.bias = bias

        self.neurons: list[Neuron_v3] = []
        for i in range(size):
            self.neurons.append(Neuron_v3(weights[i], bias))

    # Perform back prop - Back prop stage 1
    def backprop(self, target: list[float]):
        for neuron in self.neurons:
            neuron.backprop(target)

    # Returns the layer output for a back prop pass - back prop stage 2
    def backward_out(self, target: list[float]):
        self.backprop(target)
        bwd_out = []
        for neuron in self.neurons:
            bwd_out.append(neuron.dloss_dx)
        return bwd_out

    def back_layer_output(self):
        border_print_v1("Backprop Layer Output:")
        for neuron in self.neurons:
            load_print(f"{neuron.dloss_dx}")


# Independent iteration of DenseLayer corresponding to the 4th version of Neuron class
class DenseLayer_v4:

    def __init__(
        self,
        num_neurons: int,
        weights: list[list[float]],
        bias: list[float],
    ):

        self.num_neurons = num_neurons
        self.weights = weights
        self.bias = bias

        self.neurons: list[Neuron_v4] = []
        for i in range(num_neurons):
            self.neurons.append(Neuron_v4(weights[i], bias[i]))

    def layer_forward(
        self,
        x: list[float],
    ):
        fwd_vals = []
        for neuron in self.neurons:
            neuron.forward_calc(x)
            fwd_vals.append(neuron.a)

        return fwd_vals

    def layer_backprop(
        self,
        dloss_das: list[float] | str,
    ) -> str | list[float]:
        bprop_vals: list[float] = []
        if len(dloss_das) != self.num_neurons:
            return "Dimensionality Error! Check initialisation..."
        else:
            for i in range(self.num_neurons):
                # print(f"in layer, neuron no: {i}")
                self.neurons[i].backprop_calc(dloss_das[i])
            num_neuron_in_prev_layer = len(self.neurons[0].dloss_dx)
            for i in range(num_neuron_in_prev_layer):
                temp_gross_dloss_dx = 0
                for j in range(self.num_neurons):
                    temp_gross_dloss_dx += self.neurons[j].dloss_dx[i]
                bprop_vals.append(temp_gross_dloss_dx)

            return bprop_vals


# Representing a DenseLayer completely using matrices and not neurons
class DenseLayer_v5:

    def __init__(
        self,
        weights: list[list[float]],
        bias: list[float],
        activation=identity,
        der_activation=der_identity,
    ):
        self.weights = weights
        self.bias = [
            bias
        ]  # converting list to matrix for matrix operation compatibility
        self.activation = activation
        self.der_activation = der_activation

        self.num_neurons = len(weights)
        self.num_inputs = len(weights[0])

        self.fwd = 0
        self.bwd = 0

    def layer_forward(
        self,
        x: list[list[float]],
    ) -> list[list[float]]:
        if len(x[0]) == self.num_inputs:
            self.bwd = 0
            self.fwd = 1
            self.x = x
            x_t = mat_transpose(self.x)
            self.z = mat_mul(self.weights, x_t)
            bias_t = mat_transpose(self.bias)
            self.activation_args = mat_add(self.z, bias_t)
            # TODO: add matrix versions of activation functions (identity works without the activation version too)
            self.a = self.activation(self.activation_args)
            return mat_transpose(self.a)
        else:
            return [[]]

    def layer_fwd_debug(self):
        if self.fwd == 1:
            border_print_v1("Dimensions of layer properties:")
            load_print(f"Shape of weights: {mat_shape(self.weights)}")
            load_print(f"Shape of bias: {mat_shape(self.bias)}")
            load_print(f"Shape of layer input: {mat_shape(self.x)}")
            load_print(f"Shape of activation args: {mat_shape(self.activation_args)}")
            load_print(f"Shape of layer output: {mat_shape(mat_transpose(self.a))}")

            # TODO: prepare a switch for verbose debug
            """
            border_print_v1("Layer Input and Output:")
            load_print(f"Input: {self.x}")
            load_print(f"Output: {mat_transpose(self.a)}")
            """
        else:
            load_print("Please run forward pass first!")

    # to get from activated output to normal output
    def hadamard_transfer(self, dL_da):
        dL_dactivation_args = self.der_activation(self.activation_args)
        dL_dactivation_args_t = mat_transpose(dL_dactivation_args)
        return hadamard_product(dL_da, dL_dactivation_args_t)

    # prepare the dL_dw matrix
    def prep_dL_dw(self, had_prod):
        had_prod_t = mat_transpose(had_prod)
        dactivation_args_dz = []
        for _ in range(self.num_neurons):
            temp = []
            for _ in range(1):
                temp.append(1.0)
            dactivation_args_dz.append(temp)
        self.dL_dz = hadamard_product(had_prod_t, dactivation_args_dz)
        return mat_mul(self.dL_dz, self.x)

    # to prepare the dL_db matrix
    def prep_dL_db(self, had_prod):
        dactivation_args_db = []
        for _ in range(1):
            temp = []
            for _ in range(self.num_neurons):
                temp.append(1.0)
            dactivation_args_db.append(temp)
        return hadamard_product(had_prod, dactivation_args_db)

    # backprop for a layer represented as matrix
    def layer_backprop(self, dL_da):
        if len(dL_da[0]) != self.num_neurons:
            return "Dimensionality Error! Check initialisation..."
        else:
            if self.fwd == 0:
                return f"Please perform forward pass first!"
            else:
                self.bwd = 1
                had_prod = self.hadamard_transfer(dL_da)
                self.dL_dw = self.prep_dL_dw(had_prod)
                self.dL_db = self.prep_dL_db(had_prod)
                w_t = mat_transpose(self.weights)
                back_prop_t = mat_mul(w_t, self.dL_dz)
                self.dL_dx = mat_transpose(back_prop_t)
                return self.dL_dx

    # backprop for an output layer designed as a matrix
    def layer_backprop_from_logits(self, dL_dactivation_args_from_logits):
        if len(dL_dactivation_args_from_logits[0]) != self.num_neurons:
            return "Dimensionality Error! Check initialization..."
        else:
            if self.fwd == 0:
                return f"Please perform forward pass first"
            else:
                self.bwd = 1
                self.dL_dw = mat_mul(
                    mat_transpose(dL_dactivation_args_from_logits), self.x
                )
                self.dL_db = dL_dactivation_args_from_logits.copy()
                w_t = mat_transpose(self.weights)
                back_prop_t = mat_mul(
                    w_t, mat_transpose(dL_dactivation_args_from_logits)
                )
                self.dL_dx = mat_transpose(back_prop_t)
                return self.dL_dx

    def layer_bwd_debug(self):
        if self.fwd == 1:
            if self.bwd == 1:
                border_print_v1("Dimensions of backprop value properties")
                load_print(f"Shape of dL_dw: {mat_shape(self.dL_dw)}")
                load_print(f"Shape of dL_db: {mat_shape(self.dL_db)}")
                load_print(
                    f"Shape of dL_dx (actual backprop value): {mat_shape(self.dL_dx)}"
                )

                # TODO: Create a switch for verbose debug output
                """
                border_print_v1("Analytical Gradient values")
                load_print(f"dL_dw: {self.dL_dw}")
                load_print(f"dL_db: {self.dL_db}")
                """
            else:
                load_print("Please run backward pass first!")
        else:
            load_print(
                "Please run forward pass and then backward pass to generate values to debug"
            )


def compare_with_numerical_gradient():
    function_header(
        "Executing comparision for comparing analytical and numerical gradients"
    )
    border_print_v1("Analytical Gradients:")
    n = Neuron_v2([3], 1)
    n.forward([2])
    n.backprop()
    n.view_props()
    from backprop import chain_rule_discovery

    border_print_v1("Numerical Gradients")
    chain_rule_discovery()


# for designing a DenseLayer as a matrix
def layer_as_matrix():
    function_header("Executing layer forward operation in terms of matrices")
    x = [[2, 3, 4]]
    w = [[1, 3, 5], [2, 4, 6]]
    b = [[10, 20]]
    w_t = mat_transpose(w)
    z = mat_mul(x, w_t)
    a = mat_add(z, b)
    print("Note activation function not yet added...")
    print(f"z = w.x")
    print(f"z = {z}")
    print(f"a = w.x + b")
    print(f"a = {a}")


# Test cases:
def neuron_forward_test():
    print(f"Executing test cases for forward function of neuron class...")
    time.sleep(3)
    n1 = Neuron([2, 1], 3)
    print(f"forward([5, 4]) = {n1.forward([5, 4])}")


def neuron_v2_forward_test():
    function_header("Executing test cases for forward function of neuron v2 class")
    n1 = Neuron_v2([1, 2, 3], 5)
    n1.forward([2, 3, 4])
    load_print(f"calculating forward([2, 3, 4])...")
    n1.backprop()
    load_print(f"performing back prop...")
    n1.view_props()


def ten_neuron_fwd_test():
    print("Executing test cases for ten neurons accepting the same input...")
    time.sleep(3)
    input = [0.32, 0.55]
    print(f"Input: {input}")
    for i in range(10):
        w_i = [round(random.random(), 2) for _ in range(2)]
        b_i = round(random.random(), 2)
        n_i = Neuron(w_i, b_i)
        f_i = n_i.forward(input)
        print(f"----Printing details of Neuron {i + 1}----")
        time.sleep(2)
        print(f"Weights: {w_i}")
        print(f"Bias: {b_i}")
        print(f"Forward pass: {f_i:.2f}")


def dense_layer_v1_forward_test():
    print(f"Executing test cases for forward function of dense layer v1 class...")
    time.sleep(3)
    input = [0.17, 0.62]
    b = round(random.random(), 2)
    n_list = []
    print(f"Input: {input}")
    for i in range(3):
        w_i = [round(random.random(), 2) for _ in range(2)]
        n_list.append(Neuron(w_i, b))
    l = DenseLayer_v1(n_list)
    output = l.layer_forward(input)
    print("----Printing output of Dense Layer 'l'----")
    time.sleep(2)
    print(f"Layer output: {[round(x, 2) for x in output]}")


def dense_layer_v2_forward_test():
    print(
        f"Executing test cases for forward function of dense layer version 2 class..."
    )
    time.sleep(3)
    input = [0.17, 0.62]
    b = round(random.random(), 2)
    print(f"Input: {input}")
    num_neurons = 3
    weights_per_neuron = len(input)
    weight_matrix = [
        [round(random.random(), 2) for _ in range(weights_per_neuron)]
        for _ in range(num_neurons)
    ]
    l = DenseLayer_v2(num_neurons, weight_matrix, b)
    output = l.layer_forward(input)
    print("----Printing output of Dense Layer v2 l----")
    time.sleep(2)
    print(f"Layer output: {[round(x, 2) for x in output]}")


def dense_layer_v2_2_forward_test():
    function_header(
        "Executing test cases for the forward function of dense layer version 2.2 class..."
    )
    weights = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
    bias = 0
    x = [7.0, 8.0, 9.0]
    l = DenseLayer_v2_2(2, weights, bias)
    l.forward(x)
    l.layer_output()


def dense_layer_v5_forward_test():
    function_header(
        " Executing test cases for the forward function of dense layer version 5 class"
    )
    weights = [[1.0, 3.0, 5.0], [2.0, 4.0, 6.0]]
    bias = [10.0, 20.0]
    l = DenseLayer_v5(weights, bias, identity)
    x = [[2.0, 3.0, 4.0]]
    a = l.layer_forward(x)
    l.layer_fwd_debug()


if __name__ == "__main__":
    function_header("Running test cases for the layers.py file")
    # neuron_forward_test()
    # ten_neuron_fwd_test()
    # dense_layer_v1_forward_test()
    # dense_layer_v2_forward_test()
    # neuron_v2_forward_test()
    # compare_with_numerical_gradient()
    # dense_layer_v2_2_forward_test()
    # layer_as_matrix()
    dense_layer_v5_forward_test()
