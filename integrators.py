import jax
import jax.numpy as jnp
import numpy as np
from jax import random, grad, jit, vmap,jacobian
jax.config.update("jax_enable_x64", True)
import matplotlib.pyplot as plt
from NN_init import target_function,init_params
from classic_optimizer import train_test_model,plot_model,update_der
from NNcoordination import vectorize_params,unvectorize_params,unvectorize_params_jitable,get_quad,get_boundary,forward,forward_vec,prep_unvectorize
from NGS_helpers import mass_NGS,dx1_NGS
import time
import ipdb
key = random.PRNGKey(0)
d = 2  # Set input dimension (change as needed)
params = init_params(key, d)
unvect_params = jit(unvectorize_params_jitable, static_argnums=(2,3,))

def forward_vec(vec,params,x,split_indices,shapes):
    params2 = unvectorize_params_jitable(vec,params,split_indices,shapes)
    return forward(params2,x)

# Used for transport equation
'''
def ddx1_unjit(omega_samples,params,split_indices,shapes):
    th = vectorize_params(params)
    def single_grad(x_col):
        x_reshaped = jnp.reshape(x_col, (2, 1))
        return forward_vec(th, params, x_reshaped,split_indices,shapes).squeeze()
    # Compute gradients for all samples in a vectorized manner
    grads = jax.vmap(jax.grad(single_grad))(omega_samples.T)  
    x_tr = omega_samples
    vs = jnp.array([-x_tr[1],x_tr[0]]).T
    pointddx = vs[:,0]*grads[:,0]+vs[:,1]*grads[:,1]
    return pointddx.reshape(1, -1)
ddx1_ = jit(ddx1_unjit,static_argnums=(2,3,)) '''

# Evaluates laplacian OK
def dddx1_unjit(omega_samples, params, split_indices, shapes):
    th = vectorize_params(params)

    # Single point evaluation
    def f_scalar(x): 
        x_reshaped = jnp.reshape(x, (2, 1))
        return forward_vec(th, params, x_reshaped, split_indices, shapes).squeeze()

    laplacian = lambda x: jnp.trace(jax.jacobian(jax.grad(f_scalar))(x))
    ddx_vals = jax.vmap(laplacian)(omega_samples.T)  # shape (N, 2)
    return ddx_vals[None, :] # returns shape (1,N)
dddx1_ = jit(dddx1_unjit,static_argnums=(2,3,)) 


class Integrator():
    def __init__(self,params,Mquad,eps,GL=True):
        self.params = params
        self.params0 = params
        self.params_stage = params
        self.a     = -jnp.pi
        self.b     =  jnp.pi
        self.Mquad = Mquad
        self.Mplot = 50
        self.Bquad = Mquad
        self.delta_tol = None
        self.GL = GL
        # We have M^2 samples and 4*(M-1) boundary points
        if not GL:
            self.omega_samples = get_quad(self.a,self.b,self.Mquad)
            self.boundary_points = get_boundary(self.a,self.b,self.Bquad)
            print("Not using GL quad rule.")

        else:
            def gauss_legendre_square(n):
                # 1D Gauss–Legendre nodes/weights on [-1,1]
                x, w = np.polynomial.legendre.leggauss(n)

                # Map nodes to [-π, π]
                x = np.pi * x
                w = np.pi * w   # Correct scaling of weights

                # 2D tensor product
                X, Y = np.meshgrid(x, x, indexing='ij')
                W = np.outer(w, w)

                # Flatten in the same order as X,Y
                points = jnp.array([X.flatten(), Y.flatten()])
                weights = jnp.array(W.flatten())

                return points, weights

            def gauss_legendre_boundary_square(n):
                # 1D Gauss–Legendre on [-1,1]
                x, w = np.polynomial.legendre.leggauss(n)
                x = np.pi * x      # map to [-π, π]
                w = np.pi * w      # scale weights

                points = []
                weights = []
                # Bottom edge: y = -π
                for i in range(n):
                    points.append((x[i], -np.pi))
                    weights.append(w[i])
                # Top edge: y = +π
                for i in range(n):
                    points.append((x[i], np.pi))
                    weights.append(w[i])
                # Left edge: x = -π
                for i in range(n):
                    points.append((-np.pi, x[i]))
                    weights.append(w[i])
                # Right edge: x = +π
                for i in range(n):
                    points.append((np.pi, x[i]))
                    weights.append(w[i])

                return np.array(points), np.array(weights)
            self.omega_samples, self.weights = gauss_legendre_square(Mquad)
            self.boundary_points, self.weights_b = gauss_legendre_boundary_square(Mquad)
        self.xx_plot = get_quad(self.a,self.b,self.Mplot)
        self.eps = eps

    def integrate(self,T,N,return_values = False):
        tau = T*1.0/N
        self.delta_tol = tau
        err_estimate = 0 
        if return_values:
            vals = np.zeros((len(self.xx_plot[0]),N+1) )
            vals[:,0] = forward(self.params,self.xx_plot)
        for j in range(0,N):
            t = tau*j
            if j%10 == 0:
                print("Step:",j)
            deltasq = self.make_step(tau)
            '''if deltasq/self.eps > 100 or deltasq < self.delta_tol/10:
                self.eps = self.eps*2
            elif deltasq > 10*self.delta_tol and deltasq/self.eps < 10:
                self.eps = self.eps/2
            #print("epssss:",self.eps)'''
            err_estimate +=tau*jnp.sqrt(deltasq)
            if return_values:
                vals[:,j+1]=forward(self.params,self.xx_plot)
        if return_values:
            return err_estimate,vals
        return err_estimate

    def make_step(self,tau):
        pass

    def ddx1(self, params):
        split_indices,shapes = prep_unvectorize(params)
        return ddx1_(self.omega_samples,params,split_indices,shapes)
    
    def dddx1(self, params):
        split_indices,shapes = prep_unvectorize(params)
        return dddx1_(self.omega_samples,params,split_indices,shapes)


class Integrator_fitting_RK4(Integrator):
    def make_step(self, tau):
        if self.GL == True:
            th = vectorize_params(self.params)
            f = target_function(self.omega_samples) - forward(self.params0, self.omega_samples)
            split_indices, shapes = prep_unvectorize(self.params)
            # -----------------------
            # Runge–Kutta stage k1
            # -----------------------
            M_NGS, _, grad_phi = mass_NGS(self.params, th, self.omega_samples,
                                        split_indices, shapes)
            # QUADRATURE CHANGE HERE ---------------
            # Old: rhs = (2π)^2/Mquad^2 * (f @ grad_phi.T)[:,0,0]
            # New:
            rhs = ( (f * self.weights) @ grad_phi.T )[:, 0, 0]
            # --------------------------------------
            M_reg = M_NGS + self.eps**2 * jnp.eye(len(rhs))
            k1 = jnp.linalg.solve(M_reg, rhs)
            params_k1 = unvectorize_params(th + 0.5 * tau * k1, self.params)
            # -----------------------
            # Runge–Kutta stage k2
            # -----------------------
            M_NGS, _, grad_phi = mass_NGS(params_k1, th + 0.5 * tau * k1,
                                        self.omega_samples, split_indices, shapes)
            rhs = ( (f * self.weights) @ grad_phi.T )[:, 0, 0]
            M_reg = M_NGS + self.eps**2 * jnp.eye(len(rhs))
            k2 = jnp.linalg.solve(M_reg, rhs)
            params_k2 = unvectorize_params(th + 0.5 * tau * k2, self.params)
            # -----------------------
            # Runge–Kutta stage k3
            # -----------------------
            M_NGS, _, grad_phi = mass_NGS(params_k2, th + 0.5 * tau * k2,
                                        self.omega_samples, split_indices, shapes)
            rhs = ( (f * self.weights) @ grad_phi.T )[:, 0, 0]
            M_reg = M_NGS + self.eps**2 * jnp.eye(len(rhs))
            k3 = jnp.linalg.solve(M_reg, rhs)
            params_k3 = unvectorize_params(th + tau * k3, self.params)
            # -----------------------
            # Runge–Kutta stage k4
            # -----------------------
            M_NGS, _, grad_phi = mass_NGS(params_k3, th + tau * k3,
                                        self.omega_samples, split_indices, shapes)
            rhs = ( (f * self.weights) @ grad_phi.T )[:, 0, 0]
            M_reg = M_NGS + self.eps**2 * jnp.eye(len(rhs))
            k4 = jnp.linalg.solve(M_reg, rhs)
            # Update parameters
            th = th + tau / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            self.params = unvectorize_params(th, self.params)
        elif self.GL == False:
            th = vectorize_params(self.params)
            f = target_function(self.omega_samples) - forward(self.params0,self.omega_samples)
            # Create system and solve
            split_indices,shapes = prep_unvectorize(self.params)
            # Create system and solve: k1
            M_NGS,_,grad_phi= mass_NGS(self.params,th,self.omega_samples,split_indices,shapes)
            rhs = 1.0/self.Mquad**2*(2*jnp.pi)**2*(f @ grad_phi.T)[:,0,0]
            M_reg = M_NGS + self.eps**2*jnp.eye(len(rhs))
            k1 = jnp.linalg.solve(M_reg,rhs)
            params_k1 = unvectorize_params(th+0.5*tau*k1,self.params)
            # Create system and solve: k2
            M_NGS,_,grad_phi= mass_NGS(params_k1,th+0.5*tau*k1,self.omega_samples,split_indices,shapes)
            rhs = 1.0/self.Mquad**2*(2*jnp.pi)**2*(f @ grad_phi.T)[:,0,0]
            M_reg = M_NGS + self.eps**2*jnp.eye(len(rhs))
            k2 = jnp.linalg.solve(M_reg,rhs)
            params_k2 = unvectorize_params(th+0.5*tau*k2,self.params)
            # Create system and solve: k3
            M_NGS,_,grad_phi= mass_NGS(params_k2,th+0.5*tau*k2,self.omega_samples,split_indices,shapes)
            rhs = 1.0/self.Mquad**2*(2*jnp.pi)**2*(f @ grad_phi.T)[:,0,0]
            M_reg = M_NGS + self.eps**2*jnp.eye(len(rhs))
            k3 = jnp.linalg.solve(M_reg,rhs)
            params_k3 = unvectorize_params(th+tau*k3,self.params)
            # Create system and solve: k4
            M_NGS,_,grad_phi= mass_NGS(params_k3,th+tau*k3,self.omega_samples,split_indices,shapes)
            rhs = 1.0/self.Mquad**2*(2*jnp.pi)**2*(f @ grad_phi.T)[:,0,0]
            M_reg = M_NGS + self.eps**2*jnp.eye(len(rhs))
            k4 = jnp.linalg.solve(M_reg,rhs)
            th = th + tau/6*(k1+2*k2+2*k3+k4)
            self.params = unvectorize_params(th,self.params)
        return 0


    
# Midpoint rule
@jit
def make_sys_(Mquad,M_nodes,A_nodes,tau):
    C_nodes = 1.0/tau*M_nodes - 0.5*A_nodes
    C_NGS = (2 * jnp.pi) ** 2 / Mquad**2 * (jnp.transpose(C_nodes, (2, 0, 1)) @ C_nodes )
    return C_NGS[:,0,:],C_nodes
 
class Midpoint_Transport(Integrator):
    def make_sys(self,M_nodes,A_nodes,tau):
        return make_sys_(self.Mquad,M_nodes,A_nodes,tau)

    def make_rhs(self,C_nodes,tau):
        evals       = forward(self.params,self.omega_samples)
        evals_stage = forward(self.params_stage,self.omega_samples)
        diffquot    = (evals_stage-evals)/tau
        dx1_n       = self.ddx1(self.params)
        dx1_np1     = self.ddx1(self.params_stage)
        ftr = 1.0/2*(dx1_n+dx1_np1) - diffquot
        f_source = jnp.sin(self.omega_samples[0,:])**2+jnp.sin(self.omega_samples[1,:])**2
        f = ftr
        rhs = 1.0/self.Mquad**2*(2*jnp.pi)**2*(f @ C_nodes.T)[:,0,0]
        return f,rhs

    def make_step(self,tau,fake=False):
        th = vectorize_params(self.params)
        th_stage = th
        split_indices,shapes = prep_unvectorize(self.params)
        M_NGS,_,M_nodes = mass_NGS(self.params,th,self.omega_samples,split_indices,shapes)
        A_NGS,_,A_nodes = dx1_NGS( self.params,th,self.omega_samples,split_indices,shapes)
        C_NGS,C_nodes = self.make_sys(M_nodes,A_nodes,tau)
        C_reg = C_NGS + self.eps**2/tau**2*jnp.eye(C_NGS.shape[0])
        c,low = jax.scipy.linalg.cho_factor(C_reg)
        Am_it = 20
        for j in range(Am_it):
            f,b = self.make_rhs(C_nodes,tau)
            th_update = jax.scipy.linalg.cho_solve((c,low),b)
            th_stage  = th_stage + 0.8**j*th_update
            self.params_stage = unvectorize_params(th_stage,self.params)
            deltasq = 1.0/self.Mquad**2*(2*jnp.pi)**2*jnp.linalg.norm(C_nodes @ th_update-f)**2
        self.params = self.params_stage
        return deltasq
    def it(self):
        pass


def fit_model_to_function():
    N = 20
    a = -jnp.pi
    b = jnp.pi
    params = train_test_model()
    t1 = time.time()
    Fit = Integrator_fitting_RK4(params)
    Fit.eps = 0.01
    Fit.integrate(1,N)
    Fit.params0 = Fit.params
    plot_model(Fit.params,a,b)
    t2 = time.time()
    print(t2-t1," Fitted.")
    mp_transport = Midpoint_Transport(Fit.params) 
    mp_transport.eps = 0.01
    err_est = mp_transport.integrate(10,100)
    t3 = time.time()
    print(t3-t2," Integrated.")
    plot_model(mp_transport.params,a,b)
    return params 

