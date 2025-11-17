import jax
import jax.numpy as jnp
import numpy as np
from jax import random, grad, jit, vmap,jacobian
jax.config.update("jax_enable_x64", True)
import matplotlib.pyplot as plt
from NN_init import target_function,exact_solution,init_params
from classic_optimizer import train_test_model,plot_model,update_der
from NNcoordination import vectorize_params,unvectorize_params,unvectorize_params_jitable,get_quad,forward,forward_vec,prep_unvectorize
from NGS_helpers import mass_NGS,dx1_NGS
from integrators import Integrator_fitting_RK4,Midpoint_Transport
from integrators_heat import Implicit_Heat
import time
import os, pickle
import scipy.io


import matplotlib.animation as animation
def make_video():
    N = 2**np.arange(6,9)
    EPS = [0.1,0.001]
    err_estimate = np.zeros((len(EPS),len(N)))    
    err = np.zeros((len(EPS),len(N)))    
    a = -jnp.pi
    b = jnp.pi
    Mplot = 50
    T=1
    x_domain = get_quad(a,b,Mplot)
    need_fitting = True
    # Load NN parameters
    params = None
    
    if os.path.exists('params_e-3.txt'):
        with open('params_e-3.txt', 'rb') as f:
            params = pickle.load(f)
    else: 
        params = train_test_model()
        with open('params_e-3.txt','wb') as f:
            pickle.dump(params, f)
    if need_fitting:
        # Fit initial condition: we do double fitting and we increase 
        # the quadrature points to get a better initial condition  
        print("Initializing fitting initial condition.")

        Mquad_fit = 40
        eps_fit = 0.00005
        Fit = Integrator_fitting_RK4(params,Mquad_fit,eps_fit,GL=False)
        err_est, values = Fit.integrate(1,100,return_values=True)
        params = Fit.params
        val = forward(params, x_domain)
        # print("Loading previously computed params.")

        print("Error after fitting:", 2*jnp.pi/Mplot*np.linalg.norm(val-target_function(x_domain)))
        print("---------------------------------------------------------------------")
        Fit = Integrator_fitting_RK4(Fit.params, Mquad_fit, eps_fit,GL=False)
        err_est, values = Fit.integrate(1,100,return_values=True)
        print("Fitted.")
        #with open('params_e-3.txt','wb') as f:
        #    pickle.dump(Fit.params, f)

        params = Fit.params
    val = forward(params, x_domain)
    # print("Loading previously computed params.")

    print("Error after fitting:", 2*jnp.pi/Mplot*np.linalg.norm(val-target_function(x_domain)))
    print("---------------------------------------------------------------------")
  
    Mquad = 25
    for e in range(len(EPS)):
        for i in range(len(N)):
            print("---------Initializing scheme: eps = "+str(EPS[e])+", N = "+str(N[i])+", Mquad = "+str(Mquad)+"------------")
            
            ie_heat = Implicit_Heat(params, Mquad, EPS[e], False)
            
            print("Starting time integration.")
            err_est,values = ie_heat.integrate(T,N[i],return_values=True)
            err[e,i] = 2*jnp.pi/Mplot*np.linalg.norm(values[:,N[i]]-exact_solution(x_domain,T))
            err_estimate[e,i] = err_est
            print("Error:", err)
            print("Error_est:",err_est)

            # Plotting and animation code
            '''fig = plt.figure(figsize=(5, 5))
            ax = fig.add_subplot(111, projection="3d")
            def update(frame):
                ax.clear()
                ax.plot_trisurf(x_domain[0], x_domain[1],values[:,frame], cmap='viridis')
                return ax
            ani = animation.FuncAnimation(fig, update, frames=N+1, blit=False)
            ani.save("data/output.gif", writer='pillow', fps=10)
            plot_model(params,a,b)
            plt.show()'''
    scipy.io.savemat('errors_heat.mat', {
    'errors': err,
    'errors_est': err_estimate,
    'N_s': N
    })
    return params 


params = make_video()