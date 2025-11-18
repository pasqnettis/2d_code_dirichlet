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
import ipdb
import io
import matplotlib.animation as animation
from matplotlib import cm
import numpy as np
from PIL import Image

def animate_3d_surface(data, N, filename="animation.gif", fps=10, elev=30, azim=45):
    """
    Animate a 3D function f:[-pi,pi]^2 x [0,T] -> R.
    
    Parameters:
        data: np.ndarray of shape (N^2, T)
        N: int, number of grid points per dimension
        filename: str, output GIF filename
        fps: int, frames per second
        elev: float, elevation angle for 3D view
        azim: float, azimuth angle for 3D view
    """
    T = data.shape[1]
    x = np.linspace(-np.pi, np.pi, N)
    y = np.linspace(-np.pi, np.pi, N)
    X, Y = np.meshgrid(x, y)
    
    # Reshape data into (N, N) for each time step
    frames = []
    for t in range(T):
        Z = data[:, t].reshape(N, N)
        
        fig = plt.figure(figsize=(4,4))
        ax = fig.add_subplot(111, projection='3d')
        ax.plot_surface(X, Y, Z, cmap=cm.viridis, edgecolor='k', linewidth=0.5, rstride=1, cstride=1)
        
        # Set view
        ax.view_init(elev=elev, azim=azim)
        
        # Remove axes ticks for clarity
        ax.set_xticks(np.linspace(-np.pi, np.pi, 5))
        ax.set_yticks(np.linspace(-np.pi, np.pi, 5))
        ax.set_zticks(np.round(np.linspace(Z.min(), Z.max(), 5),2))
        
        # Save frame to a numpy array
        fig.canvas.draw()
        img = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
        img = img.reshape(fig.canvas.get_width_height()[::-1] + (3,))
        frames.append(Image.fromarray(img))
        plt.close(fig)
    
    # Save as GIF
    frames[0].save(
        filename,
        save_all=True,
        append_images=frames[1:],
        duration=int(1000/fps),
        loop=0
    )
    print(f"Saved animation to {filename}")
def make_video():
    N = 2**np.arange(6,9)
    EPS = [0.001,0.0001]
    err_estimate = np.zeros((len(EPS),len(N)))    
    err = np.zeros((len(EPS),len(N)))    
    a = -jnp.pi
    b = jnp.pi
    Mplot = 50
    T=1
    x_domain = get_quad(a,b,Mplot)
    need_fitting = False
    # Load NN parameters
    params = None
    
    if os.path.exists('params_e-3_nop.txt'):
        with open('params_e-3_nop.txt', 'rb') as f:
            params = pickle.load(f)
    else: 
        params = train_test_model()
        with open('params_e-3_nop.txt','wb') as f:
            pickle.dump(params, f)
    if need_fitting:
        # Fit initial condition: we do double fitting and we increase 
        # the quadrature points to get a better initial condition  
        print("Initializing fitting initial condition.")

        Mquad_fit = 35
        eps_fit = 0.0001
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
        with open('params_e-3.txt','wb') as f:
            pickle.dump(Fit.params, f)

        params = Fit.params
    val = forward(params, x_domain)
    # print("Loading previously computed params.")

    print("Error after fitting:", 2*jnp.pi/Mplot*np.linalg.norm(val-target_function(x_domain)))
    print("---------------------------------------------------------------------")
  
    Mquad = 20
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
            #animate_3d_surface(values, 50, filename='animation.gif', fps=10, elev=30, azim=45)
        scipy.io.savemat('errors_heat.mat', {
            'errors': err[:e+1,:],
            'errors_est': err_estimate[:e+1,:],
            'N_s': N
            })
    
    return params 


params = make_video()