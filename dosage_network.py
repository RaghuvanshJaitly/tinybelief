#We used two hidden neurons with softplus activation functions because a single softplus neuron can only
# produce an increasing or decreasing curve. By combining two differently weighted activations,
# the network can balance their contributions to learn a more complex nonlinear relationship that rises and then falls.

import numpy as np
import matplotlib.pyplot as plt

#constants
learning_rate = 0.05
tolerance = 0.000001
max_epochs = 5000

#generate reproducible random numbers
rng = np.random.default_rng(42)
w = rng.standard_normal(4)
b = np.zeros(3)
prev_loss = None

Dosage = [0.0, 0.5, 1.0]
efficacy = [0.0, 1.0, 0.0]


for epoch in range(max_epochs):
    #loss for one epoch
    total_loss = 0
    w_gradients = np.zeros(4)
    b_gradients = np.zeros(3)
    
    for x_val, label in zip(Dosage, efficacy):
        #score 1
        z1 = b[0] +(w[0] * x_val) 
        #score 2
        z2 = b[1] + (w[1] * x_val)
        
        #activation1
        h1 = np.log(1 + np.exp(z1))
        #activation2
        h2 = np.log(1 + np.exp(z2))
        
        #weighted h1
        weighted_h1 = h1 * w[2]
        #weighted h1
        weighted_h2 = h2 * w[3]
        
        #predicted efficacy
        predicted_efficacy = weighted_h1 + weighted_h2 + b[2]
        
        #error
        residual = label - predicted_efficacy
        
        #row loss
        row_loss = np.square(residual)
        
        #loss total
        total_loss += row_loss
        
        #w1 contribution
        w1_gradient = -2 * residual * w[2] * (np.exp(z1)/(1 + np.exp(z1))) * x_val
        #add it to total gradient for w1
        w_gradients[0] += w1_gradient
        #w1 contribution
        w2_gradient = -2 * residual * w[3] * (np.exp(z2)/(1 + np.exp(z2))) * x_val
        #add it to total gradient for w2
        w_gradients[1] += w2_gradient
        #b1 contribution
        b1_gradient = -2 * residual * w[2] * (np.exp(z1)/(1 + np.exp(z1))) * 1
        #add it to the total gradient for b1
        b_gradients[0] += b1_gradient
        #b2 contribution
        b2_gradient = -2 * residual * w[3] * (np.exp(z2)/(1 + np.exp(z2))) * 1
        #add it to the total gradient for b2
        b_gradients[1] += b2_gradient
        #w3 contribution
        w3_gradient = -2 * residual * (h1)
        #add it to the total gradient for w3
        w_gradients[2] += w3_gradient
        #w4 contribution
        w4_gradient = -2 * residual * (h2)
        #add it to the total gradient for w4
        w_gradients[3] += w4_gradient
        #b3 contribution
        b3_gradient = -2 * residual * 1
        #add it to the total gradient for b3
        b_gradients[2] += b3_gradient
    
    if prev_loss != None:
        loss_change = abs(prev_loss - total_loss)
        if loss_change < tolerance:
            break
    #step size for gradient size
    w_step_sizes = w_gradients * learning_rate
    b_step_sizes = b_gradients * learning_rate
    
    w -= w_step_sizes
    b -= b_step_sizes
    
    prev_loss = total_loss
    
x_val = np.linspace(0, 1, 100)

z1 = b[0] +(w[0] * x_val) 
z2 = b[1] + (w[1] * x_val)

h1 = np.log(1 + np.exp(z1))
h2 = np.log(1 + np.exp(z2))

weighted_h1 = h1 * w[2]
weighted_h2 = h2 * w[3]

predicted_efficacy = weighted_h1 + weighted_h2 + b[2]
plt.figure(figsize=(9, 5))

plt.plot(
    x_val,
    predicted_efficacy,
    color="royalblue",
    linewidth=2.5,
    label="Neural network prediction"
)

plt.scatter(
    Dosage,
    efficacy,
    color="crimson",
    s=70,
    zorder=3,
    label="Training data"
)

plt.title("Learned Dosage-Efficacy Relationship", fontsize=14, fontweight="bold")
plt.xlabel("Dosage")
plt.ylabel("Efficacy")
plt.grid(alpha=0.2, linestyle="--")
plt.legend()
plt.tight_layout()
plt.show()