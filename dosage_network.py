# Define dosage inputs and observed efficacy values
# Initialize four weights randomly using the standard normal distribution
# Initialize three biases to zero
# Define learning rate, tolerance and maximum epochs

# For each epoch:
    # Reset total loss and gradient accumulators

    # For each training example:
        # Forward pass
        # Calculate the score for each hidden neuron
        # Apply softplus to obtain both hidden activations
        # Combine hidden activations using output weights and bias
        # Calculate the predicted efficacy

        # Calculate the squared residual and accumulate loss

        # Backpropagation
        # Calculate the gradient for each output-layer parameter
        # Calculate the gradient for each hidden-layer parameter using the chain rule
        # Accumulate the gradient contributions

    # Perform gradient descent on all seven parameters
    # Check convergence

# Make predictions using the trained network
# Plot the learned dosage-efficacy curve

import numpy as np
import matplotlib.pyplot as plt

#constants
learning_rate = 0.1
tolerance = 0.000001
max_epochs = 1000

rng = np.random.default_rng(42)
w = rng.standard_normal(4)
b = np.zeros(3)

Dosage = [0.0, 0.5, 1.0]
efficacy = [0.0, 1.0, 0.0]