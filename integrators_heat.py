from integrators import *
from NGS_helpers import *
import ipdb

@jit
def make_sys_(Mquad,M_nodes,A_nodes,tau):
    C_nodes = 1.0/tau*M_nodes - A_nodes
    C_NGS = (2 * jnp.pi) ** 2 / Mquad**2 * (jnp.transpose(C_nodes, (2, 0, 1)) @ C_nodes )
    return C_NGS[:,0,:],C_nodes
 
class Implicit_Heat(Integrator):
    def make_sys(self,M_nodes,A_nodes,tau):
        return make_sys_(self.Mquad,M_nodes,A_nodes,tau)

    def make_rhs(self,C_nodes,B_L2,B_grad_1,B_grad_2,B_grad_3,B_grad_4,tau):
        evals       = forward(self.params,self.omega_samples)
        evals_stage = forward(self.params_stage,self.omega_samples)
        diffquot    = (evals_stage-evals)/tau

        dx1_np1     = self.dddx1(self.params_stage)
        rk          = -dx1_np1 + diffquot
        sigmak      = vectorize_params(self.params_stage)- vectorize_params(self.params)

        alphak_L2   = forward(self.params_stage,self.boundary_points)/tau # Term coming from the L^2 part of the H^1 norm


        def forward_stage_eval(point):
            point = point.reshape((2,1))
            return jnp.squeeze(forward(self.params_stage,point))

        forward_stage_grads = jax.grad(forward_stage_eval)
        alphak_grad_1 = (jax.vmap(forward_stage_grads)(self.boundary_points[:,:self.Bquad-1].T))[:,0]/tau
        alphak_grad_2 = (jax.vmap(forward_stage_grads)(self.boundary_points[:,self.Bquad-1:2*(self.Bquad-1)].T))[:,1]/tau
        alphak_grad_3 = (jax.vmap(forward_stage_grads)(self.boundary_points[:,2*(self.Bquad-1):3*(self.Bquad-1)].T))[:,0]/tau
        alphak_grad_4 = (jax.vmap(forward_stage_grads)(self.boundary_points[:,3*(self.Bquad-1):4*(self.Bquad-1)].T))[:,1]/tau
        alphak_grad_1.reshape(1,-1)
        alphak_grad_2.reshape(1,-1)
        alphak_grad_3.reshape(1,-1)
        alphak_grad_4.reshape(1,-1)

        assert alphak_grad_1.shape == alphak_grad_2.shape and alphak_grad_3.shape == alphak_grad_4.shape and alphak_grad_4.shape == alphak_grad_1.shape
        #f_source = jnp.sin(self.omega_samples[0,:])**2+jnp.sin(self.omega_samples[1,:])**2

        rhs = -1.0/self.Mquad**2*(2*jnp.pi)**2*(rk @ C_nodes.T)[:,0,0]
        rhs += -self.eps**2/tau**2*sigmak # this is actually h*sigmak


        e = 1.0/(self.Bquad-1)*(2*jnp.pi) * ((alphak_L2@B_L2.T)[:,0,0]+ 
             (alphak_grad_1@B_grad_1.T)[:,0] + 
             (alphak_grad_2@B_grad_2.T)[:,0] +
             (alphak_grad_3@B_grad_3.T)[:,0] +
             (alphak_grad_4@B_grad_4.T)[:,0])

        rhs += -e

        return rk,sigmak, alphak_L2, alphak_grad_1, alphak_grad_2, alphak_grad_3, alphak_grad_4, rhs

    def make_step(self,tau,fake=False):
        th = vectorize_params(self.params)
        th_stage = th
        split_indices,shapes = prep_unvectorize(self.params)
        M_NGS,_,M_nodes = mass_NGS(self.params,th,self.omega_samples,split_indices,shapes)
        A_NGS,_,A_nodes = ddx1_NGS(self.params,th,self.omega_samples,split_indices,shapes) # Laplacian operator for the heat equation
        C_NGS,C_nodes = self.make_sys(M_nodes,A_nodes,tau)
        
        # Component responsible for L2 norm on the boundary
        _,_,B_L2 = mass_NGS_boundary(self.params,th,self.boundary_points,split_indices,shapes)
        B_L2 /= tau

        # Components accounting for the H1 seminorm of each one of the four sides on the boundary
        _,_,B_grad_1 = dx1_boundary_NGS(self.params,th,self.boundary_points[:,:self.Bquad-1],split_indices,shapes,0) # The 0's and 1's indicate along which direction the gradient is considered
        _,_,B_grad_2 = dx1_boundary_NGS(self.params,th,self.boundary_points[:,self.Bquad-1:2*(self.Bquad-1)],split_indices,shapes,1)
        _,_,B_grad_3 = dx1_boundary_NGS(self.params,th,self.boundary_points[:,2*(self.Bquad-1):3*(self.Bquad-1)],split_indices,shapes,0)
        _,_,B_grad_4 = dx1_boundary_NGS(self.params,th,self.boundary_points[:,3*(self.Bquad-1):4*(self.Bquad-1)],split_indices,shapes,1)


        # assert B_grad_1.shape == B_grad_2.shape and B_grad_3.shape == B_grad_4.shape and B_grad_4.shape == B_grad_1.shape

        B_grad_1 /= tau
        B_grad_2 /= tau
        B_grad_3 /= tau
        B_grad_4 /= tau

        # We sum up all the contributions for the boundary
        D = ((jnp.transpose(B_L2,(2,0,1)) @ B_L2)[:,0,:]+
            (jnp.transpose(B_grad_1,(2,0,1)) @ B_grad_1)[:,0,:] +
            (jnp.transpose(B_grad_2,(2,0,1)) @ B_grad_2)[:,0,:] +
            (jnp.transpose(B_grad_3,(2,0,1)) @ B_grad_3)[:,0,:] + 
            (jnp.transpose(B_grad_4,(2,0,1)) @ B_grad_4)[:,0,:])

        C_reg = C_NGS + 3*self.eps**2/tau**2*jnp.eye(C_NGS.shape[0]) + D

        print("-------Diagnostics-------")
        reg_strength = self.eps**2/tau**2
        C_NGS_norm = jnp.linalg.norm(C_NGS)
        D_norm = jnp.linalg.norm(D)

        print(f"Regularization: {reg_strength:.2e}")
        print(f"C_NGS norm: {C_NGS_norm:.2e}")  
        print(f"D norm: {D_norm:.2e}")
        print(f"Reg/C_NGS ratio: {reg_strength/C_NGS_norm:.2e}")
        

        
        c,low = jax.scipy.linalg.cho_factor(C_reg)
        Am_it = 25
        for j in range(Am_it):
            rk,sigmak,alphak_L2,ak1,ak2,ak3,ak4,b = self.make_rhs(C_nodes,B_L2,B_grad_1,B_grad_2,B_grad_3,B_grad_4,tau) 
            
            th_update = jax.scipy.linalg.cho_solve((c,low),b)
            damping = 0.8**j#jnp.minimum(1.0, 0.5/(j+1))
            th_stage  = th_stage + damping*th_update
            self.params_stage = unvectorize_params(th_stage,self.params)
            def diagnostic():
                    cond_number = jnp.linalg.cond(C_reg)
                    solution_change = jnp.linalg.norm(forward(self.params_stage, self.omega_samples) - 
                                    forward(self.params, self.omega_samples))
                    param_change = jnp.linalg.norm(th_stage - th)
                    print(f"Step {j}: κ={cond_number:.2e}, Δsol={solution_change:.2e}, Δθ={param_change:.2e}")
                    return cond_number, solution_change, param_change
            
            if j == Am_it-1:
                deltasq = 1.0/self.Mquad**2*(2*jnp.pi)**2*jnp.linalg.norm(C_nodes @ th_update+rk)**2
                deltasq += jnp.linalg.norm(th_update)**2*self.eps**2/tau**2
                deltasq += jnp.linalg.norm(tau*sigmak+th_update)**2*1/2*self.eps**2/tau**2
                #print("Other terms:",deltasq)
                bound = 1.0/(self.Bquad-1)*(2*jnp.pi)*jnp.linalg.norm(B_L2@th_update+alphak_L2)**2
                bound += 1.0/(self.Bquad-1)*(2*jnp.pi)*jnp.linalg.norm(B_grad_1@th_update+ak1)**2
                bound += 1.0/(self.Bquad-1)*(2*jnp.pi)*jnp.linalg.norm(B_grad_2@th_update+ak2)**2
                bound += 1.0/(self.Bquad-1)*(2*jnp.pi)*jnp.linalg.norm(B_grad_3@th_update+ak3)**2
                bound += 1.0/(self.Bquad-1)*(2*jnp.pi)*jnp.linalg.norm(B_grad_4@th_update+ak4)**2
                deltasq += bound
                data = diagnostic()
                
                #print("Boundary term:",bound)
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

