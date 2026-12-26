import numpy as np
import matplotlib.pylab as plt

#input XOR
X = np.array([[0,0], [0,1], [1, 1], [1,0]])

#output
y = np.array([0, 1, 0, 1]).reshape(4,1)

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

W1 = w[:4].reshape(2,2)
W2 = w[4:].reshape(2,1)
B1 = b[:2].reshape(1,2)
B2 = b[2:].reshape(1,1)

for epoch in range(max_epochs):
    #z1 and z2
    Z1 = X@W1 + B1
    #h1 and h2
    H = 1/(1 + np.exp(-Z1))

    #zout
    Z2 = H@W2 + B2
    P = 1/(1 + np.exp(-Z2))
    L = -(y * np.log(P) + (1 - y) * np.log(1 - P))
    total_loss = np.sum(L)

    #Loss's derivative with respect to zout
    dZ2 = P - y
    #Loss's derivative with respect to b3
    dB2 = np.sum(dZ2, axis=0, keepdims=True)
    #Loss's derivative with respect to W5 and w6
    dW2 = H.T @ dZ2

    #sigmoid deriavtive
    sigmoid_derivative = H * (1 - H)
    #derivative of loss with respect to hidden activations
    dH = dZ2 @ W2.T
    #derivative of loss with respect z1 and z2
    dZ1 = dH * sigmoid_derivative
    #derivative of loss with respect to b1 and b2
    dB1 = np.sum(dZ1, axis=0, keepdims=True)
    #derivative of loss with respect to w1,w2,w3 and w4
    dW1 = X.T @dZ1

        
    if prev_loss is not None:
        loss_change = prev_loss - total_loss
            
        if abs(loss_change) < tolerance:
            break
    W1_step_sizes = learning_rate * dW1
    W2_step_sizes = learning_rate * dW2
    B1_step_sizes = learning_rate * dB1
    B2_step_sizes = learning_rate * dB2
    
    W1 -= W1_step_sizes
    W2 -= W2_step_sizes
    B1 -= B1_step_sizes
    B2 -= B2_step_sizes
    
    prev_loss = total_loss

Z1 = X @ W1 + B1
H = 1 / (1 + np.exp(-Z1))

Z2 = H @ W2 + B2
P = 1 / (1 + np.exp(-Z2))

predictions = (P >= 0.5).astype(int)
print("\n========== TRAINED PARAMETERS ==========")

print("\nHidden Layer Weights (W1):\n", W1)
print("\nHidden Layer Biases (B1):\n", B1)

print("\nOutput Layer Weights (W2):\n", W2)
print("\nOutput Layer Bias (B2):\n", B2)

print("\n========== FORWARD PROPAGATION ==========")

print("\nInputs (X):\n", X)
print("\nHidden Layer Scores (Z1):\n", Z1)
print("\nHidden Layer Activations (H):\n", H)
print("\nOutput Layer Scores (Z2):\n", Z2)
print("\nPredicted Probabilities (P):\n", P)
print("\nPredictions:\n", (P >= 0.5).astype(int))
print("\nExpected Labels:\n", y)

print("\n========== TRAINING SUMMARY ==========")

print(f"Epochs: {epoch + 1}")
print(f"Total Loss: {total_loss:.6f}")
print(f"Accuracy: {np.mean((P >= 0.5) == y) * 100:.2f}%")

#Graph code by Astra 6.3

# Create a continuous grid of inputs
x1 = np.linspace(-0.5, 1.5, 600)
x2 = np.linspace(-0.5, 1.5, 600)

xx, yy = np.meshgrid(x1, x2)

grid = np.column_stack((xx.ravel(), yy.ravel()))

# Forward propagation using trained parameters
Z1 = grid @ W1 + B1
H = 1 / (1 + np.exp(-Z1))

Z2 = H @ W2 + B2
P = 1 / (1 + np.exp(-Z2))

# Reshape predictions into a 2D surface
surface = P.reshape(xx.shape)

# Create figure
fig, ax = plt.subplots(figsize=(12, 14))
fig.patch.set_facecolor("#F5F0E6")

# Decision surface
ax.contourf(
    xx, yy, surface,
    levels=150,
    cmap="magma"
)

# Fine contour lines
ax.contour(
    xx, yy, surface,
    levels=35,
    colors="white",
    linewidths=0.4,
    alpha=0.35
)

# Decision boundary
ax.contour(
    xx, yy, surface,
    levels=[0.5],
    colors="white",
    linewidths=2
)

# Original XOR training points
for point, label in zip(X, y.flatten()):
    ax.scatter(
        point[0], point[1],
        s=250,
        color="white" if label == 0 else "#161625",
        edgecolors="white",
        linewidths=1.5,
        zorder=5
    )

# Minimalist styling
ax.set_aspect("equal")
ax.set_xticks([])
ax.set_yticks([])

for spine in ax.spines.values():
    spine.set_visible(False)

# Typography
fig.text(
    0.125, 0.89, "XOR",
    fontsize=80,
    fontweight="bold",
    color="#161625"
)

fig.text(
    0.88, 0.90, "T I N Y B E L I E F   /   01",
    ha="right",
    fontsize=14,
    family="monospace",
    color="#161625"
)

fig.text(
    0.125, 0.125,
    "NEURAL NETWORK  /  2–2–1  /  SIGMOID  /  BCE",
    fontsize=12,
    family="monospace",
    color="#161625"
)

fig.text(
    0.88, 0.125,
    f"{epoch + 1:,} EPOCHS",
    ha="right",
    fontsize=12,
    family="monospace",
    color="#161625"
)

# Export print-quality artwork
plt.savefig("xor_art.png", dpi=300, facecolor=fig.get_facecolor())
plt.savefig("xor_art.pdf", facecolor=fig.get_facecolor())

plt.show()