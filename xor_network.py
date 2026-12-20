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
max_epochs = 1000

#generate reproducible random numbers
rng = np.random.default_rng(42)
w = rng.standard_normal(6)
b = np.zeros(3)
prev_loss = None


for epoch in range(max_epochs):
    total_loss = 0
    w_gradients = np.zeros(6)
    b_gradients = np.zeros(3)
    
    for x_val, label in zip(X, y):
       z1 = (x_val[0] * w[0]) + (x_val[1] * w[2]) + b[0]
       z2 = (x_val[0] * w[1]) + (x_val[1] * w[3]) + b[1]
       
       h1 = 1/(1 + np.exp(-z1))
       h2 = 1/(1 + np.exp(-z2))
       
       z_out = (h1 * w[4]) + (h2 * w[5]) + b[2]
       p = 1/(1 + np.exp(-z_out))