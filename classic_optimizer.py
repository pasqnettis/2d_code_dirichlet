import jax
import jax.numpy as jnp
from jax import random,jit
from jax.tree_util import tree_flatten, tree_unflatten,tree_leaves
jax.config.update("jax_enable_x64", True)
from NNcoordination import forward,grad_output,vectorize_params,unvectorize_params
from NN_init import target_function,init_params

# Loss function with generalized regularization term
def loss_fn(params, x, lambda_reg=0.01):
    preds = forward(params, x)
    mse_loss = jnp.mean((preds - target_function(x))**2)  # MSE loss
    # Compute squared gradient penalty over all input dimensions
    return mse_loss 

# Gradient descent update
@jit
def update(params, x, lr=0.2, lambda_reg=0.1):
    grads = jax.grad(loss_fn)(params, x, lambda_reg)
    return jax.tree_util.tree_map(lambda p, g: p - lr * g, params, grads)
@jit
def update_der(params, upd):
    return jax.tree_util.tree_map(lambda p, g: p + g, params, upd)

def train_test_model():
    # Training loop
    key = random.PRNGKey(0)
    d = 2  # Set input dimension (change as needed)
    params = init_params(key, d)
    # Generate training data in d-dimensional space
    N = 20
    a = -jnp.pi
    b = jnp.pi
    xx = jnp.linspace(a, b, N)  # (1, N)
    #x_train = jnp.vstack([x_train  for i in range(d)])  # (d, N)
    X, Y = jnp.meshgrid(xx, xx)
    # Flatten and stack to create (2, N) input
    X_flat, Y_flat = X.flatten(), Y.flatten()
    x_train = jnp.vstack((X_flat, Y_flat))
    for epoch in range(10000):
        params = update(params, x_train, lr=0.1, lambda_reg=0.1)
        if epoch % 1000 == 0:
            print(f"Epoch {epoch}, Loss: {loss_fn(params, x_train):.6f}")
    # Test the model
    x_test = jnp.linspace(a, b, 10).reshape(1, -1)
    x_test = jnp.vstack([x_test for _ in range(d)])  # Shape (d, 10)
    ## Plotting
    return params
    # Generate a grid for visualization

import matplotlib.pyplot as plt
def plot_model(params,a,b):
    x_vals = jnp.linspace(a, b, 200)
    y_vals = jnp.linspace(a, b, 200)
    X, Y = jnp.meshgrid(x_vals, y_vals)
    # Flatten and stack to create (2, N) input
    X_flat, Y_flat = X.flatten(), Y.flatten()
    input_grid = jnp.vstack((X_flat, Y_flat))
    # Get predictions
    Z_pred = forward(params, input_grid).reshape(X.shape)
    # Ground truth
    Z_true = target_function(input_grid).reshape(X.shape)-Z_pred
    # Plot predictions
    fig = plt.figure(figsize=(12, 5))
    ax1 = fig.add_subplot(121, projection="3d")
    ax1.plot_surface(X, Y, Z_pred, cmap="viridis")
    ax1.set_title("Neural Network Approximation")
    ax1.view_init(elev=90, azim=90, roll=0)
    ax2 = fig.add_subplot(122, projection="3d")
    ax2.plot_surface(X, Y, Z_true, cmap="plasma")
    ax2.set_title("True Function")
    ax2.view_init(elev=90, azim=90, roll=0)
    fig.colorbar
    return None
