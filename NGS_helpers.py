import jax
from jax import jit,random
import jax.numpy as jnp
from NNcoordination import prep_unvectorize,vectorize_params,unvectorize_params,unvectorize_params_jitable,get_quad,forward
from NN_init import init_params
import ipdb
key = random.PRNGKey(0)
d = 2  # Set input dimension (change as needed)
params = init_params(key, d)
unvect_params = jit(unvectorize_params_jitable, static_argnums=(2,3,))
split_indices,shapes = prep_unvectorize(params)

def forward_vec(vec,params,x,split_indices,shapes):
    params2 = unvectorize_params_jitable(vec,params,split_indices,shapes)
    return forward(params2,x)

# OK
def mass_NGS_unjit(params,th,x_train,split_indices,shapes):
    M_nodes  = jax.jacobian(lambda v: forward_vec(v,params, x_train,split_indices,shapes))(th)
    Mquad = M_nodes.shape[1]
    M_NGS   = (2*jnp.pi)**2/Mquad*(jnp.transpose(M_nodes,(2,0,1)) @ M_nodes)
    return M_NGS[:,0,:],None,M_nodes

mass_NGS =jit(mass_NGS_unjit,static_argnums=(3,4,))

# OK
def mass_NGS_boundary_unjit(params,th,x_train,split_indices,shapes):
    M_nodes  = jax.jacobian(lambda v: forward_vec(v,params, x_train,split_indices,shapes))(th)
    Mquad = M_nodes.shape[1]
    # On the whole boundary we have 4*(Mquad-1) boundary points
    M_NGS   = (8*jnp.pi)/(Mquad)*(jnp.transpose(M_nodes,(2,0,1)) @ M_nodes) 
    return M_NGS[:,0,:],None,M_nodes

mass_NGS_boundary =jit(mass_NGS_boundary_unjit,static_argnums=(3,4,))

# This is not used for the heat equation
def dx1_NGS_unjit(params,th, x,split_indices,shapes):
    #split_indices,shapes = prep_unvectorize(params)
    def ddx1(v, params, x_tr):
        def single_eval(x_col):
            x_reshaped = jnp.reshape(x_col, (2, 1))
            return forward_vec(v, params, x_reshaped,split_indices,shapes).squeeze()
        # Compute gradients for all samples in a vectorized manner
        grads = jax.vmap(jax.grad(single_eval))(x_tr.T)  # x_tr.T shape: (num_samples, 2)
        # vs = jnp.array([-x_tr[1],x_tr[0]]).T
        # pointddx = vs[:,0]*grads[:,0]+vs[:,1]*grads[:,1]

        pointddx = grads#[:,0]
        return pointddx#.reshape(1, -1)  # Shape: (1, num_samples)
    # Compute Jacobian using forward-mode AD if parameters are fewer than samples
    A_nodes = jax.jacrev(lambda v: ddx1(v, params, x))(th)

    Mquad = A_nodes.shape[1]
    # Reshape and compute the matrix product
    A_NGS = (2 * jnp.pi) ** 2 / Mquad * (jnp.transpose(A_nodes, (2, 0, 1)) @ A_nodes )

    return A_NGS[:, 0, :], None, A_nodes
dx1_NGS =jit(dx1_NGS_unjit,static_argnums=(3,4,))

# Should be OK
def dx1_NGS_boundary_unjit(params,th, x,split_indices,shapes,dir):
    # split_indices,shapes = prep_unvectorize(params)
    def ddx1(v, params, x_tr):
        def single_eval(x_col):
            x_reshaped = jnp.reshape(x_col, (2, 1))
            return forward_vec(v, params, x_reshaped,split_indices,shapes).squeeze()
        # Compute gradients for all samples in a vectorized manner
        grads = jax.vmap(jax.grad(single_eval))(x_tr.T)  # x_tr.T shape: (num_samples, 2)
        

        # On the boundary we need only one column of the gradient, depending 
        # on whether we are on a horizontal or on a vertical side
        pointddx = grads[:,dir]

        return pointddx.reshape(1, -1)  # Shape: (1, num_samples)
    # Compute Jacobian using forward-mode AD if parameters are fewer than samples
    A_nodes = jax.jacrev(lambda v: ddx1(v, params, x))(th)

    Mquad = A_nodes.shape[1]
    # Reshape and compute the matrix product
    A_NGS = (2 * jnp.pi) / (Mquad)* (jnp.transpose(A_nodes, (2, 0, 1)) @ A_nodes )

    return A_NGS[:, 0, :], None, A_nodes
dx1_boundary_NGS =jit(dx1_NGS_boundary_unjit,static_argnums=(3,4,5,))

# Evaluates spacial laplacian of the parametric solution
# Should be OK
def ddx1_NGS_unjit(params, th, x_train, split_indices, shapes):
    def ddx1(v, params, x_tr):
        
        # Single point evaluation
        def f_scalar(x): 
            x_reshaped = jnp.reshape(x, (2, 1))
            return forward_vec(v, params, x_reshaped, split_indices, shapes).squeeze()

        # Laplacian 
        laplacian = lambda x: jnp.trace(jax.jacobian(jax.grad(f_scalar))(x))
        ddx_vals = jax.vmap(laplacian)(x_tr.T)  # shape (N, 2)
        # Return as shape (1, N)
        return ddx_vals[None, :]

    # Compute Jacobian of ddx1 with respect to vectorized params th
    A_nodes = jax.jacrev(lambda v: ddx1(v, params, x_train))(th)

    # Mquad is number of nodes (second dimension of A_nodes)
    Mquad = A_nodes.shape[1]

    # Build the NGS quadrature matrix
    # A_nodes has shape (param_dim, 1, N)
    # We want shape: (param_dim, N, N) -> then select first row-col
    At = jnp.transpose(A_nodes, (2, 0, 1))  # now (N, param_dim, 1)
    A_NGS = (2 * jnp.pi)**2 / Mquad * (At @ A_nodes)

    return A_NGS[:, 0, :], None, A_nodes

ddx1_NGS = jit(ddx1_NGS_unjit, static_argnames=['split_indices', 'shapes'])



'''
## A more simple but more inefficient implementation, without using jit.
def dx1_NGS_simple(params, x):
    def ddx1(v,params,x_tr):
        ddxf = jax.jacrev(lambda x: forward_vec(v,params, jnp.reshape(x,(2,1))))
        pointddx = jnp.array([ddxf(x_tr[:,j])[0][0][0] for j in range(len(x_tr[0]))]).T
        return pointddx.reshape((1,-1))
    v    = vectorize_params(params)
    grad_ddxf  = jax.jacrev(lambda v: ddx1(v,params, x))(v)
    Mquad = grad_ddxf.shape[1]
    A_NGS   = (2*jnp.pi)**2/Mquad*(jnp.transpose(grad_ddxf,(2,0,1)) @ grad_ddxf)
    return A_NGS[:,0,:],None,grad_ddxf
'''