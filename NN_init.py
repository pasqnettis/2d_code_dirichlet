import jax.numpy as jnp

from jax import random, grad, jit, vmap,jacobian

# General target function: example f(x) = exp(-||x||^2)
def target_function(x):
    return jnp.sin(x[0]/2-jnp.pi/2)*jnp.sin(x[1]/2-jnp.pi/2)

    
def exact_solution(x,t):
    return jnp.exp(-t/2)*jnp.sin(x[0]/2-jnp.pi/2)*jnp.sin(x[1]/2-jnp.pi/2)

# Initialize network parameters dynamically for dimension d
def init_params(key, d, hidden_size=5):
    keys = random.split(key, 6)
    return {
        "b_input": random.normal(keys[0], (d, 1),dtype=jnp.float64),   # Bias for input layer
        "W1": random.normal(keys[1], (hidden_size, d),dtype=jnp.float64),  
        "b1": random.normal(keys[1], (hidden_size, 1),dtype=jnp.float64),
        "W2": random.normal(keys[2], (hidden_size, hidden_size),dtype=jnp.float64),
        "b2": random.normal(keys[2], (hidden_size, 1),dtype=jnp.float64),
        "W3": random.normal(keys[3], (hidden_size, hidden_size),dtype=jnp.float64),
        "b3": random.normal(keys[3], (hidden_size, 1),dtype=jnp.float64),
        "W4": random.normal(keys[4], (hidden_size, hidden_size),dtype=jnp.float64),
        "b4": random.normal(keys[4], (hidden_size, 1),dtype=jnp.float64),
        "W_out": random.normal(keys[5], (1, hidden_size),dtype=jnp.float64),  # Single output neuron
        "b_out": random.normal(keys[5], (1, 1),dtype=jnp.float64),
    }
