"""
Sub-NLP of the multi-block ADMM reformulation for training a collocation-based Neural ODE.

The T independent observed trajectories of the target dynamical system are partitioned into B blocks.
A block is a segment of a single or multiple trajectories, stitched together block-diagonally into
one sub-NLP. Block b holds S_b trajectories and its own local copy theta_b of the NN parameters,
which the ADMM consensus penalty pulls towards the consensus parameters theta_bar shared by all blocks.
This script builds the sub-NLP of ONE block; admm.py builds one per block and runs the ADMM iterations.

The data are passed as one dictionary per trajectory, so trajectories may have different observation times
and numbers of observations. Every trajectory shares the same time span [0, end_time] and number of collocation nodes.
"""
import warnings
import numpy as np 
import time
from pathlib import Path
from scipy.interpolate import CubicSpline
import pyomo.environ as pyo
from pyomo.opt import SolverStatus, TerminationCondition
from pyomo.common.errors import ApplicationError

from src.models.simultaneous.barycentric_lagrange_collocation import BarycentricInterpolation

class NODEPyomo:
    """
    Pyomo model of the sub-NLP of one ADMM block (the S_b = num_traj trajectories passed in trajs),
    solved with IPOPT. With admm_submodel=False the consensus penalty is dropped, leaving a
    standalone monolithic NLP over those trajectories.
    """
    def __init__(self,
            trajs: list,
            layer_sizes: list,
            end_time: float,
            state_lower_bound: float, state_upper_bound: float,
            param_lower_bound: float, param_upper_bound: float,
            l2_reg_param: float,
            admm_submodel: bool = True,
            admm_penalty_param: float = None,
            transcription_method: str = 'dc',
            irrdc_param: float = None,
            num_res_eval_nodes: int = None,
            seed: int = None,
            resample_obs: bool = False,
            num_colloc_nodes: int = None
    ):
        '''
        Args:
            - trajs: list of S_b trajectory dictionaries of this block, each with
                'obs_times': (num_obs,) strictly increasing observation times in [0, end_time]
                'Y_obs':     (num_obs, state_dim) the states observed at those times
              Other entries are ignored, so the dictionaries of the data loaders can be passed as they are.
            - end_time: end of the time span [0, end_time], shared by every trajectory.
            - resample_obs: how the data misfit term is formed (same as node_pyomo_mono.NODEPyomo).
                False: fit the collocation polynomial to the raw observations positioned at obs_times.
                       Needs obs_times[0] == 0, because the initial condition is pinned to the first observation.
                True: interpolate the raw observations with a cubic spline and resample the spline at the collocation nodes.
                      The initial condition is the spline value at t = 0.
            - num_colloc_nodes: collocation nodes per trajectory (N), the same for every trajectory. May be left as None only
                with resample_obs=True when every trajectory has the same number of observations (N is then that number).
        '''
        self.rng = np.random.default_rng(seed) # if seed = None -> nondeterministic; int -> reproducible

        '''DESIGN CHOICE: the data are per-trajectory dictionaries, so trajectories may differ in their observation times and
        number of observations. Every trajectory shares the time span [0, end_time] and the node count N, so one collocation
        grid and one D_colloc (and one set of IRR-DC matrices) serve all of them. Only obs_times, Y_obs, num_obs_per_traj,
        L_obs and Y_ref are held per trajectory (as lists, indexed by trajectory).'''
        self.trajs = trajs
        self.num_traj = len(trajs)
        if self.num_traj == 0:
            raise ValueError("trajs is empty.")
        self.obs_times = [np.asarray(tr['obs_times'], dtype=float) for tr in trajs] # per trajectory: (num_obs,)
        self.Y_obs = [np.asarray(tr['Y_obs'], dtype=float) for tr in trajs]         # per trajectory: (num_obs, D)
        self.num_obs_per_traj = [Y.shape[0] for Y in self.Y_obs]                    # per trajectory: number of observations
        self.state_dim = self.Y_obs[0].shape[-1]
        self.end_time = end_time
        tol = 1e-9 * max(1.0, abs(self.end_time)) # absorbs rounding in how obs_times / end_time were computed
        for traj in range(self.num_traj):
            Y, t = self.Y_obs[traj], self.obs_times[traj]
            if Y.ndim != 2 or Y.shape[1] != self.state_dim:
                raise ValueError(f"trajectory {traj}: Y_obs must be 2D (num_obs, {self.state_dim}); got {Y.shape}.")
            if t.ndim != 1 or t.shape[0] != Y.shape[0]:
                raise ValueError(f"trajectory {traj}: obs_times length must match the number of rows of Y_obs.")
            if self.state_dim > Y.shape[0]:
                warnings.warn("Y_obs should be structured such that each row represents an observation time.")
            if np.any(np.diff(t) <= 0) or t[0] < -tol or t[-1] > self.end_time + tol:
                raise ValueError(
                    f"trajectory {traj}: obs_times must be strictly increasing and lie inside [0, end_time] = [0, {self.end_time}]; "
                    f"got values from {t.min()} to {t.max()}."
                )
        if transcription_method == 'irrdc' and self.num_traj > 1:
            raise ValueError(
                "Multi-trajectory blocks (num_traj > 1) are only supported for "
                "transcription_method='dc'; got 'irrdc'."
            )

        self.resample_obs = resample_obs
        if num_colloc_nodes is not None:
            self.num_colloc_nodes = num_colloc_nodes
        elif resample_obs and len(set(self.num_obs_per_traj)) == 1:
            self.num_colloc_nodes = self.num_obs_per_traj[0] # one collocation node per observation
        else:
            raise ValueError(
                "num_colloc_nodes must be specified when resample_obs=False, or when the trajectories have different numbers of observations."
            )

        # initialise the collocation grid shared by every trajectory
        bary = BarycentricInterpolation(
            0, self.end_time,
            self.num_colloc_nodes,
            transcription_method=transcription_method,
            num_res_eval_nodes=num_res_eval_nodes
        )
        self.colloc_grid = bary.colloc_grid # (N,) colloc_grid[0] == 0
        self.bary_ws = bary.bary_ws
        self.D_colloc = bary.D_colloc # (N, N) local differentiation matrix
        self.total_colloc_nodes = self.num_traj * self.num_colloc_nodes

        '''DESIGN CHOICE: Y_star (and its initial guess Y_init) is one array stacked over the block's trajectories, (total_colloc_nodes, state_dim).
        A single trajectory 'traj' owns the N consecutive rows starting at traj * N.
        Each trajectory keeps its own variables; stacking is only bookkeeping'''
        if self.resample_obs:
            # per trajectory: (N, D) - reference data for the misfit: the observations resampled onto the collocation nodes
            self.Y_ref = [CubicSpline(self.obs_times[traj], self.Y_obs[traj], axis=0)(self.colloc_grid) for traj in range(self.num_traj)]
            self.Y_init = np.vstack(self.Y_ref) # (total_colloc_nodes, D) - initial guess for Y_star
        else:
            for traj in range(self.num_traj):
                if self.obs_times[traj][0] != self.colloc_grid[0]:
                    raise ValueError(
                        f"trajectory {traj}: with resample_obs=False the first observation must be at t = {self.colloc_grid[0]} "
                        f"(the initial condition is pinned to it); got obs_times[0] = {self.obs_times[traj][0]}."
                    )
            # per trajectory: (num_obs, N) - values of the trajectory's collocation polynomial at its obs_times
            self.L_obs = [bary.compute_obs_eval_matrix(t) for t in self.obs_times]
            self.Y_ref = self.Y_obs # per trajectory: (num_obs, D) - reference data for the misfit: the raw observations, at obs_times
            # Initial guess: piecewise-linear interpolation of the observations onto the nodes.
            self.Y_init = np.empty((self.total_colloc_nodes, self.state_dim), dtype=float)
            for traj in range(self.num_traj):
                for d in range(self.state_dim):
                    self.Y_init[traj * self.num_colloc_nodes:(traj + 1) * self.num_colloc_nodes, d] = np.interp(self.colloc_grid, self.obs_times[traj], self.Y_obs[traj][:, d])
        self.y0 = np.array([Y[0] for Y in self.Y_ref]) # (S_b, D) - value each trajectory's first node is pinned to

        self.layer_sizes = layer_sizes
        self.model = pyo.ConcreteModel()
        self.state_lower_bound = state_lower_bound
        self.state_upper_bound = state_upper_bound
        self.param_lower_bound = param_lower_bound
        self.param_upper_bound = param_upper_bound
        self.l2_reg_param = l2_reg_param 
        
        self.transcription_method = transcription_method
        if self.transcription_method == 'irrdc': 
            if irrdc_param is None or num_res_eval_nodes is None:
                raise ValueError("Need to set hyperparameter irrdc_param and num_res_eval_nodes for irrdc method.")
            self.num_res_eval_nodes = num_res_eval_nodes
            self.res_eval_grid = bary.res_eval_grid
            self.L_res = bary.L_res
            self.D_res = bary.D_res
            self.irrdc_param = irrdc_param # regularisation hyperparameter for residual penalty term 
            self.quadrature_ws = bary.quadrature_ws # quadrature weights for residual penalty term

        self.admm_submodel = admm_submodel
        if self.admm_submodel:
            if admm_penalty_param is None:
                raise ValueError("Must set penalty hyperparameter admm_penalty_param for ADMM submodel.")  
            self.admm_penalty_param = admm_penalty_param # ADMM penalty parameter for consensus penalty term 
        
        self.build_model()


    # ------------------------------ BASE MODEL BUILDING METHODS ------------------------------- #

    def initialise_weight(self, shape):
        '''Xavier initialisation of a weight matrix as pyomo Var'''
        W = self.rng.standard_normal(shape) * np.sqrt(2 / (shape[0] + shape[1]))
        def init_rule(model, i, j):
            return W[i-1, j-1] # W is a 0-indexed ndarray 
        return init_rule
    
    def initialise_bias(self, shape):
        '''Zero initialisation of a bias vector as pyomo Var'''
        b = np.zeros(shape)
        def init_rule(model, i, j):
            return b[0, i-1] # b is a 0-indexed ndarray
        return init_rule
    
    def initialise_colloc_diff_matrix(self):
        '''Initialisation of collocation-barycentric differentiation matrix as a pyomo Param.'''
        def init_rule(model, n, n_prime):
            return self.D_colloc[n-1, n_prime-1] # self.D_colloc is a 0-indexed ndarray
        return init_rule
    
    def initialise_interpolant_eval_matrix(self):
        '''Initialisation of the interpolant evaluation matrix as a pyomo Param.'''
        def init_rule(model, m, n):
            return self.L_res[m-1, n-1] # self.L_res is a 0-indexed ndarray
        return init_rule
    
    def initialise_res_diff_matrix(self):
        '''Initialisation of residual-evaluation-barycentric differentiation matrix as a pyomo Param.'''
        def init_rule(model, m, n):
            return self.D_res[m-1, n-1] # self.D_res is a 0-indexed ndarray
        return init_rule
    
    def initialise_Y_star(self):
        '''Initialisation of the approximate state trajectory Y_star as a pyomo Var: the data on the
        collocation nodes, by cubic spline (resample_obs=True) or linear interpolation (False).'''
        def init_rule(model, m, d):
            return self.Y_init[m-1, d-1] # self.Y_init is a 0-indexed ndarray
        return init_rule

    def dc_objective_rule(self, model):
        '''
        Returns the DC objective function as a pyomo expression -
        sum_{t in block b} misfit_t + S_b * ν * ||θ_b||_2^2 [+ ADMM consensus penalty], with the per-trajectory misfit
            resample_obs=False: (1/n_obs,t) sum_i ||y~_t(s_i) - y_ref,t,i||^2, y~_t(s_i) = L_obs[t][i] . Y_star_t  (s_i = obs_times[t][i])
            resample_obs=True:  (1/N) ||Y_star_t - Y_ref,t||_F^2  (node by node)
        n_obs,t, the observation times and L_obs are those of trajectory t (num_obs_per_traj[traj], obs_times[traj], L_obs[traj]).
        Y_ref is the reference data: the raw observations (False) or the observations resampled onto the nodes (True).
        The two coincide when every observation time is a collocation node.

        The misfit is summed over the S_b = num_traj trajectories stitched block-diagonally into
        this block (num_traj=1 recovers the single-trajectory objective). The L2 term is weighted
        by S_b so the B block regularisers sum to T*ν*||θ||^2 at consensus, matching the monolithic
        objective (which carries ν*||θ||^2 per trajectory). For an ADMM submodel the consensus
        penalty (ρ/2) * ||θ_b - θ_bar + (1/ρ) * λ_b||_2^2 is added (θ_bar: consensus parameters,
        λ_b: this block's dual variables).
        '''
        N = self.num_colloc_nodes
        if self.resample_obs:
            mse = sum(
                (1 / N) * sum(
                    (model.Y_star[traj * N + n, d] - self.Y_ref[traj][n-1, d-1])**2
                    for n in model.nloc
                    for d in model.d
                )
                for traj in range(self.num_traj)
            )
        else:
            mse = sum(
                (1 / self.num_obs_per_traj[traj]) * sum(
                    (sum(self.L_obs[traj][i, j-1] * model.Y_star[traj * N + j, d] for j in model.nloc if self.L_obs[traj][i, j-1] != 0.0)
                     - self.Y_ref[traj][i, d-1])**2
                    for i in range(self.num_obs_per_traj[traj])
                    for d in model.d
                )
                for traj in range(self.num_traj)
            )
        # Reg L2 norm term: S_b * ν * ||θ_b||_2^2 (one ν per trajectory in the block)
        l2_norm = sum(
            model.Ws[l].W[i, j]**2
            for l in model.l
            for i in range(1, self.layer_sizes[l-1] + 1)
            for j in range(1, self.layer_sizes[l] + 1)
        ) + sum(
            model.bs[l].b[1, j]**2
            for l in model.l
            for j in range(1, self.layer_sizes[l] + 1)
        )
        reg_mse = mse + self.num_traj * self.l2_reg_param * l2_norm

        if self.admm_submodel:
            # ADMM consensus penalty term: (ρ/2) * ||θ_b - θ_bar + (1/ρ) * λ_b||_2^2
            consensus_penalty = (model.admm_penalty_param / 2) * (sum(
                (model.Ws[l].W[i, j] - model.consensus_Ws[l].W[i, j] + (1 / model.admm_penalty_param) * model.dual_var_Ws[l].W[i, j])**2
                for l in model.l
                for i in range(1, self.layer_sizes[l-1] + 1)
                for j in range(1, self.layer_sizes[l] + 1)
            ) + sum(
                (model.bs[l].b[1, j] - model.consensus_bs[l].b[1, j] + (1 / model.admm_penalty_param) * model.dual_var_bs[l].b[1, j])**2
                for l in model.l
                for j in range(1, self.layer_sizes[l] + 1)
            ))
            return reg_mse + consensus_penalty

        return reg_mse
    
    def irrdc_objective_rule(self, model, nn_output_res):
        '''Returns the objective function for IRR-DC'''
        reg_mse = self.dc_objective_rule(model) 

        # Residual penalty term: (1 / (2 * μ)) * sum_n(w_m * ||interpolant_m||_2^2) 
        residual_penalty = (1 / (2 * self.irrdc_param)) * sum(
            self.quadrature_ws[m-1] * (model.ode_lhs_res[m, d] - nn_output_res[m-1, d-1])**2
            for m in model.m
            for d in model.d
        )

        return reg_mse + residual_penalty

    def build_model(self):

        # ------------ SETS ------------
        self.model.l = pyo.RangeSet(len(self.layer_sizes) - 1) # [1:len(self.layer_sizes)-1] as for n layers, have n-1 W matrices/b vectors
        self.model.n = pyo.RangeSet(self.total_colloc_nodes)          # ALL collocation nodes across every trajectory of the block
        self.model.nloc = pyo.RangeSet(self.num_colloc_nodes)  # local node index within a trajectory
        self.model.d = pyo.RangeSet(self.state_dim)
        self.model.m = pyo.RangeSet(self.num_res_eval_nodes) if self.transcription_method == 'irrdc' else None

        # ----- DECISION VARIABLES -----
        # Initialise approximate state trajectory
        self.model.Y_star = pyo.Var(
            self.model.n, 
            self.model.d, 
            domain=pyo.Reals, 
            initialize=self.initialise_Y_star(),  
            bounds=(self.state_lower_bound, self.state_upper_bound)
        )
        
        # Initialise NN parameters
        self.model.Ws = pyo.Block(self.model.l) 
        self.model.bs = pyo.Block(self.model.l) 
        for l in self.model.l: 
            self.model.Ws[l].W = pyo.Var(
                {i for i in range(1, self.layer_sizes[l-1] + 1)}, # self.layer_sizes is 0-indexed list 
                {j for j in range(1, self.layer_sizes[l] + 1)},
                domain=pyo.Reals,
                initialize=self.initialise_weight((self.layer_sizes[l-1], self.layer_sizes[l])),
                bounds=(self.param_lower_bound, self.param_upper_bound)
            )
            self.model.bs[l].b = pyo.Var(
                {1},
                {i for i in range(1, self.layer_sizes[l] + 1)},
                domain=pyo.Reals,
                initialize=self.initialise_bias((1, self.layer_sizes[l])),
                bounds=(self.param_lower_bound, self.param_upper_bound)
            )

        #------ INITIAL CONDITION CONSTRAINTS (one per trajectory of the block) ------
        # Each trajectory's first node (global index offset+1, offset = traj*N) is pinned to that trajectory's
        # initial condition self.y0[traj]: the first observation, or the spline value at t=0 if resample_obs.
        self.model.initial_condition = pyo.ConstraintList()
        for traj in range(self.num_traj):
            offset = traj * self.num_colloc_nodes
            for d in self.model.d:
                self.model.initial_condition.add(self.model.Y_star[offset + 1, d] == float(self.y0[traj, d-1]))

        # --------- COLLOCATION CONSTRAINT --------
        # Local (per-trajectory) collocation differentiation matrix as a pyomo Param (N x N); it is
        # repeated for every trajectory of the block in the block-diagonal operator.
        self.model.D_colloc = pyo.Param(
            self.model.nloc,
            self.model.nloc,
            domain=pyo.Reals,
            initialize=self.initialise_colloc_diff_matrix()
        )

        # Define LHS of ODE_colloc (dY_star/dt) as matrix of pyomo expressions -- BLOCK DIAGONAL:
        # the derivative at a global node uses ONLY its own trajectory's nodes.
        def ode_lhs_colloc_rule(model, g, d):
            traj = (g - 1) // self.num_colloc_nodes      # trajectory (0-indexed)
            nloc = (g - 1) % self.num_colloc_nodes + 1 # local node within the trajectory (1-indexed)
            offset = traj * self.num_colloc_nodes
            return sum(self.model.Y_star[offset + j, d] * self.model.D_colloc[nloc, j] for j in model.nloc)
        self.model.ode_lhs_colloc = pyo.Expression(
            self.model.n,
            self.model.d,
            rule=ode_lhs_colloc_rule
        )

        # Compute output of NN for collocation points as a ndarray of Pyomo expressions
        nn_output_colloc = self.nn_feedforward_pyo(self.model.Y_star, self.total_colloc_nodes) # (total_colloc_nodes, state_dim) ndarray of pyomo expressions

        #----- INTEGRATED RESIDUAL OBJECTIVE -------
        if self.transcription_method == 'irrdc':
            # Initialise the interpolant matrix for residual eval as a pyomo Param
            self.model.L_res = pyo.Param(
                self.model.m, 
                self.model.n, 
                domain=pyo.Reals, 
                initialize=self.initialise_interpolant_eval_matrix()
            )

            # Initialise the differentiation matrix for residual eval as a pyomo Param
            self.model.D_res = pyo.Param(
                self.model.m,  
                self.model.n, 
                domain=pyo.Reals, 
                initialize=self.initialise_res_diff_matrix()
            )

            # Define LHS of ODE_res (dinterpolant/dt) as matrix of pyomo expressions
            self.model.ode_lhs_res = pyo.Expression(
                self.model.m, 
                self.model.d, 
                rule=lambda model, m, d: sum(self.model.D_res[m, j] * self.model.Y_star[j, d] for j in model.n)
            )

            # Define interpolant of Y_star at residual evaluation points as matrix of pyomo expressions 
            self.model.Y_res = pyo.Expression(
                self.model.m, 
                self.model.d, 
                rule=lambda model, m, d: sum(self.model.L_res[m, j] * self.model.Y_star[j, d] for j in model.n)
            )

            # Compute output of NN at residual evaluation points as a ndarray of Pyomo expressions
            nn_output_res = self.nn_feedforward_pyo(self.model.Y_res, self.num_res_eval_nodes) # (num_res_eval_nodes, state_dim) ndarray of pyomo expressions
        
        else:
            nn_output_res = None

        #---- ADMM CONSENUS PARAMETERS AND DUAL VARIABLES -----
        if self.admm_submodel:
            # ADMM penalty parameter as a mutable scalar Param so it can be adapted
            # each ADMM iteration (residual balancing) and broadcast into the submodel objective.
            self.model.admm_penalty_param = pyo.Param(initialize=self.admm_penalty_param, mutable=True)

            # Make ADMM consensus params and dual vars mutable Pyomo Params
            self.model.consensus_Ws = pyo.Block(self.model.l)
            self.model.consensus_bs = pyo.Block(self.model.l) 
            self.model.dual_var_Ws = pyo.Block(self.model.l)
            self.model.dual_var_bs = pyo.Block(self.model.l)

            for l in self.model.l: 
                self.model.consensus_Ws[l].W = pyo.Param(
                    {i for i in range(1, self.layer_sizes[l-1] + 1)},  
                    {j for j in range(1, self.layer_sizes[l] + 1)},
                    domain=pyo.Reals,
                    initialize=0.0,
                    mutable=True
                )
                self.model.consensus_bs[l].b = pyo.Param(
                    {1},
                    {i for i in range(1, self.layer_sizes[l] + 1)},
                    domain=pyo.Reals,
                    initialize=0.0,
                    mutable=True
                )
                self.model.dual_var_Ws[l].W = pyo.Param(
                    {i for i in range(1, self.layer_sizes[l-1] + 1)}, 
                    {j for j in range(1, self.layer_sizes[l] + 1)},
                    domain=pyo.Reals,
                    initialize=0.0,
                    mutable=True
                )
                self.model.dual_var_bs[l].b = pyo.Param(
                    {1},
                    {i for i in range(1, self.layer_sizes[l] + 1)}, 
                    domain=pyo.Reals,
                    initialize=0.0,
                    mutable=True
                )

        # Build Pyomo objective function based on transcription method
        self.build_objective(nn_output_res)

        # Build Pyomo DC constraints 
        self.build_constraints(nn_output_colloc)

    def build_objective(self, nn_output_res):
        if self.transcription_method == 'dc':
            self.model.obj = pyo.Objective(rule=lambda m: self.dc_objective_rule(m), sense=pyo.minimize)

        elif self.transcription_method == 'irrdc' and nn_output_res is not None:
            self.model.obj = pyo.Objective(rule=lambda m: self.irrdc_objective_rule(m, nn_output_res), sense=pyo.minimize)

    def build_constraints(self, nn_output_colloc):
        # Define ODE equality constraint: dY_star/dt = NN(Y_star), block-diagonal over the block's trajectories.
        # Skip each trajectory's first node (its initial condition is already enforced).
        self.model.ode = pyo.ConstraintList()
        for g in range(1, self.total_colloc_nodes + 1):
            if (g - 1) % self.num_colloc_nodes == 0:
                continue # first node of a trajectory -> initial condition, skip
            for d in self.model.d:
                self.model.ode.add(self.model.ode_lhs_colloc[g, d] == nn_output_colloc[g-1, d-1])


    # ----------------------------------- TRAINING METHODS ----------------------------------- #
    
    def nn_feedforward_pyo(self, Y, num_nodes): 
        '''
        Compute a feedforward pass of the NN (act func = tanh, linear output layer) 
        Y is a time invariant pyo Var or ndarray of pyo Expressions.
        Returns: output layer activations as an ndarray (i, j) of pyo.Expressions (one for each element of Y)
        '''
        # Input activations = Y
        activations = [Y]
        # For each layer
        for l in self.model.l:
            # Create ndarray to store expressions for current layer
            current_activation = np.empty((num_nodes, self.layer_sizes[l]), dtype=object) 
            # For each unit in layer
            for u in range(1, self.layer_sizes[l] + 1):
                # For each node (collocation or residual evaluation)
                for i in range(1, num_nodes + 1):
                    # Linear output: activations[l-1] . W + b
                    if l == 1: # if at first hidden layer 
                        linear_out = sum(activations[l-1][i, d] * self.model.Ws[l].W[d, u] for d in self.model.d) + self.model.bs[l].b[1, u]
                    else:  
                        linear_out = sum(activations[l-1][i-1, k-1] * self.model.Ws[l].W[k, u] for k in range(1, self.layer_sizes[l-1] + 1)) + self.model.bs[l].b[1, u]
                    # Apply activation func: tanh for hidden layers, linear for output layer
                    if l < len(self.layer_sizes) - 1:
                        current_activation[i-1, u-1] = pyo.tanh(linear_out)
                    else:
                        current_activation[i-1, u-1] = linear_out
            activations.append(current_activation)

        return activations[-1]
    
    def freeze_vars(self):
        '''Freeze values of vars in pyomo model'''
        self.model.Y_star.fix() 
        for l in self.model.l:
            self.model.Ws[l].W.fix()
            self.model.bs[l].b.fix()

    def solve_model(self, solver_options: dict):
        '''Solve the Pyomo model using the IPOPT solver.'''
        # set up IPOPT solver
        solver = pyo.SolverFactory("ipopt", executable="/usr/local/bin/ipopt")
        
        # Every key in solver_options is forwarded to IPOPT (max_iter, tol, acceptable_*, mu_init, ...);
        # a misspelt key makes IPOPT fail loudly. Everything else (linear_solver, nlp scaling,
        # mu_strategy, HSL lib, ...) is read from the option file in the repo root
        # (CNODE/ipopt.opt) - don't also set a solver_options key there: the file's value would win.
        # print_level is not in the file; the solve below is run with tee=False, so no log is shown either way.
        for key, value in solver_options.items():
            solver.options[key] = value
        repo_root = Path(__file__).resolve().parents[3]  # .../CNODE
        option_path = repo_root / "ipopt.opt"
        if not option_path.exists():
            raise FileNotFoundError(f"IPOPT option file not found at {option_path}")
        solver.options["option_file_name"] = str(option_path)

        t0 = time.perf_counter()
        # load_solutions=True lets Pyomo load the solution straight into the model on success.
        # Wrapped in try/except so a genuinely failed solve (no solution returned) keeps the
        # submodel's warm-start params instead of raising and crashing the multiprocessing pool.
        # note: with load_solutions=True Pyomo EMPTIES result.solution after loading, so success
        # must be judged from the solver status / termination condition, NOT len(result.solution).
        result = None
        try:
            result = solver.solve(self.model, tee=False, load_solutions=True)
            tc = result.solver.termination_condition
            solution_loaded = (
                result.solver.status in (SolverStatus.ok, SolverStatus.warning)
                and tc in (
                    TerminationCondition.optimal,
                    TerminationCondition.locallyOptimal,
                    TerminationCondition.feasible,
                    TerminationCondition.maxIterations,
                )
            )
        except (ApplicationError, ValueError) as exc:
            solution_loaded = False
            print(f"Submodel solve raised {type(exc).__name__}: {exc}; keeping warm-start params.")
        solve_wall_time = time.perf_counter() - t0

        status = str(result.solver.status) if result is not None else "error"
        termination = str(result.solver.termination_condition) if result is not None else "solve_raised"
        iterations = getattr(result.solver, "iterations", None) if result is not None else None
        self.last_solve_info = {
            "status": status,
            "termination_condition": termination,
            "iterations": int(iterations) if iterations is not None else None,
            "solve_wall_time_s": solve_wall_time,
            "solution_loaded": solution_loaded,
            # Final objective IPOPT minimised this solve. Gated on solution_loaded: an
            # unloaded solve leaves warm-start params in the model, so an ungated read would
            # report the warm-start objective, not a real solve result.
            "objective": float(pyo.value(self.model.obj)) if solution_loaded else float("nan"),
        }

        if solution_loaded:
            if not self.admm_submodel:
                self.freeze_vars()
                print("\nSolve time {:.1f}s for {} iterations (termination={})\n".format(
                    solve_wall_time, iterations, termination))
        else:
            # No usable solution: the submodel keeps its warm-start (consensus) params
            # for this ADMM iteration rather than aborting the run.
            print("Submodel solve returned no usable solution "
                  "(status={}, termination={}); keeping warm-start params for this block.".format(
                      status, termination))

    
    # ------------------------------ DIAGNOSTIC & MISC METHODS ------------------------------- #

    def pyomo_var_to_numpy(self, pyo_obj, shape):
        '''Copy pyo_obj (a Pyomo Var/Param/Expression) into a numpy ndarray.'''
        return np.array([[pyo.value(pyo_obj[i, j]) for j in range(1, shape[1]+1)] for i in range(1, shape[0]+1)])

    def convert_weights(self):
        return [self.pyomo_var_to_numpy(self.model.Ws[l].W, (self.layer_sizes[l-1], self.layer_sizes[l])) for l in self.model.l]

    def convert_biases(self):
        return [self.pyomo_var_to_numpy(self.model.bs[l].b, (1, self.layer_sizes[l])) for l in self.model.l]
    
    def check_param_values(self):
        '''Print summary statistics for NN parameters.'''
        for l in self.model.l:
            W = self.pyomo_var_to_numpy(self.model.Ws[l].W, (self.layer_sizes[l-1], self.layer_sizes[l]))
            b = self.pyomo_var_to_numpy(self.model.bs[l].b, (1, self.layer_sizes[l]))
            print(f"Layer {l}: W range [{W.min():.4f}, {W.max():.4f}], |W| mean {np.abs(W).mean():.4f}")
            print(f"Layer {l}: b range [{b.min():.4f}, {b.max():.4f}], |b| mean {np.abs(b).mean():.4f}")
