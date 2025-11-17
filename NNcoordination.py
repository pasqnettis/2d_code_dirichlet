import jax
import jax.numpy as jnp
from jax import random,jit,lax
from jax.tree_util import tree_flatten, tree_unflatten,tree_leaves
jax.config.update("jax_enable_x64", True)

from NN_init import init_params
def vectorize_params(params):
    # Flatten the parameters into a single vector
    vals = jnp.concatenate([p.ravel() for p in params.values()])
    return vals

# Forward pass
@jit
def forward(params, x):
    x   = x + params["b_input"]  # Apply sine transformation to input
    h1  = jnp.tanh(jnp.dot(params["W1"], x) + params["b1"])
    h2  = jnp.tanh(jnp.dot(params["W2"], h1) + params["b2"])
    h3  = jnp.tanh(jnp.dot(params["W3"], h2) + params["b3"])
    h4 = jnp.tanh(jnp.dot(params["W4"],h3) + params["b4"])
    out = jnp.dot(params["W_out"], h4) + params["b_out"]
    return out

def get_quad(a,b,M):
    xx = jnp.linspace(a, b, M)  # (1, N)
    X, Y = jnp.meshgrid(xx, xx)
    # Flatten and stack to create (2, N) input
    X_flat, Y_flat = X.flatten(), Y.flatten()
    x_train = jnp.vstack((X_flat, Y_flat))
    return x_train
# Function to unvectorize a vector back into the params dictionary

def get_boundary(a,b,M):
    A = jnp.ones((M-1,))*a
    B = jnp.ones((M-1,))*b
    scale = jnp.linspace(a,b,M-1,endpoint=False)
    scale_r = jnp.flip(jnp.linspace(a+(b-a)/(M-1),b,M-1))

    b1 = jnp.vstack((scale,A))
    b2 = jnp.vstack((B,scale))
    b3 = jnp.vstack((scale_r,B))
    b4 = jnp.vstack((A,scale_r))
    boundary = jnp.concatenate((b1,b2,b3,b4),axis = -1)
    return boundary


def unvectorize_params(fl_v, params):
    # Extract static shapes
    shapes, sizes = zip(*[(p.shape, p.size) for p in params.values()])
    # Compute split indices (static via Python list operations)
    split_indices = jnp.cumsum(jnp.array(sizes))[:-1]  # Must be static
    # Split the flat vector
    split_values = jnp.split(fl_v, split_indices)  # This is now safe
    # Reshape each part using precomputed static shapes
    batched_vals = [v.reshape(shape) for v, shape in zip(split_values, shapes)]
    # Return as a PyTree (JAX-friendly)
    return dict(zip(params.keys(), batched_vals))

def forward_vec(vec,params,x):
    params2 = unvectorize_params(vec,params)
    return forward(params2,x)

# Compute gradient of network output w.r.t. each input dimension
def grad_output(params, x):
    return None

def prep_unvectorize(params):
    shapes, sizes = zip(*[(p.shape, p.size) for p in params.values()])
    # Indices of where the parameter starts
    spl_ind_inter = jnp.cumsum(jnp.array(sizes))[:-1]  # Must be static
    split_indices = tuple([int(i) for i in spl_ind_inter]) # <-- CORRECTED LINE
    
    # Ensure shapes is also a tuple (it should be already from zip, but good practice)
    shapes = tuple(shapes)
    return split_indices,shapes

def unvectorize_params_jitable(fl_v, params, split_indices,shapes):
    split_values = jnp.split(fl_v, split_indices)  
    batched_vals = [v.reshape(shape) for v, shape in zip(split_values, shapes)]
    return dict(zip(params.keys(), batched_vals))
