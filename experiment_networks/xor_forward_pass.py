import numpy as np

#input
X = [[0,0], [0,1], [1, 0], [1,1]] # All four possible input pairs

x_val = [0,1]   # The one input pair we're passing through the network right now
#labels
y = [0, 1, 1, 0] # Correct XOR answer for each row in X, in the same order

# Parameters learned when you trained the OR neuron
or_weights = [8.6638602923948, 8.6638602923948]
or_bias = -3.866779966647495
# Parameters learned when you trained the AND neuron
and_weights = [7.414311377625753, 7.414311377625753]
and_bias = -11.294073552477853

# Each hidden neuron calculates its own raw score for the same x_val
z_or = or_bias + np.dot(or_weights, x_val)
z_and = and_bias + np.dot(and_weights, x_val)
# Sigmoid turns each raw score into that neuron's output
h_and = 1 / (1 + np.exp(-z_and)) # How strongly AND predicts 1 for x_val
h_or = 1 / (1 + np.exp(-z_or))  # How strongly OR predicts 1 for x_val
print(f"prob of OR {h_or}")
print(f"prob of AND {h_and}")

# The final neuron receives these two numbers as its inputs
hidden_outputs = [h_or, h_and]
# You chose these parameters for the final neuron
output_weights = [1, -1]  # +1 adds the OR signal, -1 subtracts the AND signal
output_bias = -0.5  # Starting score before adding those two contributions

z_out = output_bias + np.dot(output_weights, hidden_outputs) # Raw XOR score
h_out = 1 / (1 + np.exp(-z_out))  # Predicted probability that XOR is 1 for x_val
print(h_out)

