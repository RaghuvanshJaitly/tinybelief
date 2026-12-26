import numpy as np
import matplotlib.pylab as plt

#input XOR
X = [[0,0], [0,1], [1, 1], [1,0]]

#output
y = [0, 1, 0, 1]

#learning rate for gradient descent 
learning_rate = 0.01
#accepted error tolerance to stop training
tolerance = 0.000001
#maximum epochs
max_epochs = 100000

#generate reproducible random numbers
rng = np.random.default_rng(90)
w = rng.standard_normal(6)
b = np.zeros(3)
prev_loss = None


for epoch in range(max_epochs):
    total_loss = 0
    w_gradients = np.zeros(6)
    b_gradients = np.zeros(3)
    
    for x_val, label in zip(X, y):
       #score for first neuron
       z1 = (x_val[0] * w[0]) + (x_val[1] * w[2]) + b[0]
       #score for second neuron
       z2 = (x_val[0] * w[1]) + (x_val[1] * w[3]) + b[1]
       
       #activation for first neuron 
       h1 = 1/(1 + np.exp(-z1))
       #activation for second neuron
       h2 = 1/(1 + np.exp(-z2))
       
       #score for output neuron
       z_out = (h1 * w[4]) + (h2 * w[5]) + b[2]
       #prediction
       p = 1/(1 + np.exp(-z_out))
       
       #loss function
       loss = -(label * np.log(p) + (1 - label) * np.log(1 - p))
       
       #accumulate total loss
       total_loss += loss
       
       #b1 gradient
       b_gradients[0] += (p - label) * w[4] * h1 * (1 - h1)
       
       #b2 gradient
       b_gradients[1] += (p - label) * w[5] * h2 * (1 - h2)
       
       #b3 gradient
       b_gradients[2] += p - label
       
       #w1 gradient (exactly like b1 but multiplied with x1 because bias gets added no matter what)
       w_gradients[0] += (p - label) * w[4] * h1 * (1 - h1) * x_val[0]
       
       #w2 gradient 
       w_gradients[1] += (p - label) * w[5] * h2 * (1 - h2) * x_val[0]
       
       #w3 gradient
       w_gradients[2] += (p - label) * w[4] * h1 * (1 - h1) * x_val[1]
       
       #w4 gradient
       w_gradients[3] += (p - label) * w[5] * h2 * (1 - h2) * x_val[1]
       
       #w5 gradient 
       w_gradients[4] += (p - label) * h1
       
       #w6 gradient 
       w_gradients[5] += (p - label) * h2
       
    if prev_loss != None:
        loss_change = prev_loss - total_loss
        
        if abs(loss_change) < tolerance:
            break
        
    #step size
    w_step_sizes = w_gradients * learning_rate
    b_step_sizes = b_gradients * learning_rate
    
    w -= w_step_sizes
    b -= b_step_sizes
    
    prev_loss = total_loss

for x_val, label in zip(X, y):
    
    z1 = (x_val[0] * w[0]) + (x_val[1] * w[2]) + b[0]
    z2 = (x_val[0] * w[1]) + (x_val[1] * w[3]) + b[1]
    h1 = 1/(1 + np.exp(-z1))
    h2 = 1/(1 + np.exp(-z2))
    z_out = (h1 * w[4]) + (h2 * w[5]) + b[2]
    p = 1/(1 + np.exp(-z_out))
    prediction = int(p >= 0.5)
    print(f"{x_val}  probability={p:.4f}  predicted={prediction}  expected={label}")

print("Weights:", w)
print("Biases:", b)