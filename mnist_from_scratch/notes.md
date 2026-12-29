### Why dataset.py and train.py are different files?

This is in order to seperate the concern of loading, preprocessing and preparing the data and that of actually training the weights of the the neural net using forward prop, backward prop and gradient descent. \
So, in future if I had to increase the data, modify it to include more samples (to improve the network in general) I would do so without touching the training plane at all. \
Similarly, on the other hand if I need to test and experiment different learning algorithms for performance I can do so easily by modifying the train.py.

### What information is lost during flattening? Can we retrieve it back?

Dimensionality information is lost during flattening. But all the feature based information is conserved. We might be able to retrieve the lost dimensionality information if we store it before hand and then use it to reconstruct our original input data (before flattening).

### What can the 10 output neurons?

They can represent the following things:

1. Either binary output values that would then represent the digits from 0-9. For example, the output [0, 0, 0, 0, 0, 0, 0, 1, 0, 0] represents the fact that the input image is the digit '7',
2. They can also represent probability values representing the likelihood of an input image being a particular digit. For example, the index of the neuron having the largest probability value, would tell us what input digit it was,
3. Thirdly, the output layer could also represent 10 different, but richer representation of the input layer. Richer in the sense of the characteristics of the digits; an example being [ number of horizontal strokes, number of vertical strokes, amount of curvature, presence of a closed loop, brightness in the top half, brightness in the bottom half,
   left-right symmetry, center of mass, stroke thickness, overall ink density ] (The main aim of the third hypothesis is to understand that every layer does not necessarily give theoutput representation; many hidden layers convert input to a different yet more understandable and learnable representation by performing transformations on vectors using matrices).

### Design Document of a neuron

A neuron should contain the following things:

1. The weight (w) associated with it,
2. It should accept the output from the previous layer as input (x),
3. Additionally it may also contain a bias term associated with it (b)

### Should every weight initially be 0?

If every weight is initially 0, the output of the neuron would be initially 0. This might not give a good starting point for our learning algorithm to understand the task at hand. In better words, if all the weights start at zero, every neuron in a hidden layer will perform the exact same calculations. So basically every neuron would be a clond of each other and the complete network will effectively act as a single neuron. This is also called as the **Symmetry Problem**. It leads to the network being unable to learn complex and varied features from the input vector. \
Instead, if the weights are assigned random values intially, this would mean that intrinsically we are providing an output for the neuron (whether a good one or a bad one). This output would then be interpreted in a mathemtically better way by the particular learning algorithm to proceed further with understanding the task at hand.

### What role does bias play?

Bias plays the role of defining the intrinsic activation value of a neuron. In fact, during the start of the learning phase, it is best to set the bias to 0. And then as learning occurs and the importance of different neurons vary, bias is changed and fine-tuned. \
To give a more intuitive explanation, think of bias as the neuron's tendency to activate. Basically answering the question: how likely the input is going to negatively or positively affect the output of a neuron ? This question is answered by the value of the bias.

### Should the network care only whether the prediction is correct, or should it also care how confident it was? Explain.

As a very humane thought process, I believe that the network should also care how confident it was while giving a prediction. This is because if we instruct our network in a very binary sense , it would never know the steps it has to take to give out more and more correct predictions when it sees new data (sees data it hasn't been trained on). So while we should point out to the network that whether it has done a mistake or not, we should also give a direction to the network to minimise it's chance of repeating the same mistake (same mistake as in mistake while performing the same task) again and again. \
In addition to this, an important nuance is in differentiating slight mistakes from severe mistakes. \
So, to frame this answer in a better way; 'A binary notion of correct / incorrect throws away useful information. Measuring confidence gives us a richer description of how good or bad a prediction is.

### Try to formulate a quantity that describes: How rapidly the loss changes when we change the weight.

Taking inspiration from physics, we can determine how rapidly a quantity changes w.r.t another using ratio of differences. \
In other words we can determine how rapidly the loss changes when we change the weight by finding out the rate of change of loss w.r.t. change of weight. \
This derives the following equation rate of {(change of loss) / (change of weight)}. \
More mathematically this could be represented as (loss2 - loss1) / (weight2 - weight1).

### What does the sign of the above derived quantity represent ?

It simply means the following: \

1. If sign of derived quantity is negative: increasing weight will decrease loss and vice versa (inversely proportional to each other),
2. if sign of derived quantity is positive: increasing weight will increase loss and decreasing weight will decrease loss (directly proportional to each other).

### Why does the learning rate matter ?

The learning rate can be imagined as the size with which we change our weights to minimize loss. \
If the step size (or in other words the learning rate) is too large we might jump over the local minima of the loss function.

If the step size is too small the number of iterations might not be sufficient enough to reach the effective local minima.

Hence over a series of passes, it is critical to identify the appropriate size of the learning rate.

### Discovering fully connected dense layers in a neural network

If you explore line number 29 (forward() function of Network_v1 class), you would realise that this is nothing but a fully connected neural network as all the outputs of the a layer are fed as inputs to the it's next layer.

### Designing neurons, layers and networks with generic activation functions

It is important to consider general activation functions and their derivatives while designing the network in the form of loops.

This makes it easier to extend the idea to networks in the matrices form.

### What does full-batch gradient descent mean?

Take for example our training batch includes 50000 samples. In a full batch gradient descent, one training iteration consists of:

1. Forward propagate all 50000 samples

2. Calculate loass across all samples

3. Calculate gradients using all 50,000 samples

4. Update the network parameters "once"
