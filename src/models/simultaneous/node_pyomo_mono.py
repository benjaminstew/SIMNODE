"""
Monolithic training of a collocation-based Neural ODE over T independent observed trajectories of
the target dynamical system, stitched together into a single NLP.
The NLP is block diagonal: each trajectory has its own set of variables and constraints,
and the coupling between trajectories is only through the shared NN parameters.

The data are passed as one dictionary per trajectory, so trajectories may have different observation times
and numbers of observations. Every trajectory shares the same time span [0, end_time] and number of collocation nodes.
"""
import os
import time
import warnings
from pathlib import Path
import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline
import pyomo.environ as pyo
from pyomo.opt import SolverStatus, TerminationCondition
from pyomo.common.errors import ApplicationError
from src.models.simultaneous.barycentric_lagrange_collocation import BarycentricInterpolation

class NODEPyomo:
    """
    Monolithic Pyomo model to train a single collocation-based Neural ODE jointly over T
    trajectories with the IPOPT solver, using block-diagonal NLP structure. 
    """
    def __init__(self,
            trajs: list[dict],
            end_time: float,
            layer_sizes: list,
            state_lower_bound: float, state_upper_bound: float,
            param_lower_bound: float, param_upper_bound: float,
            l2_reg_param: float,
            seed: int = None,
            resample_obs: bool = False,
            num_colloc_nodes: int = None,
            transcription_method: str = 'dc',
            irrdc_param: float = None,
            num_res_eval_nodes: int = None
    ):
        '''
        Args:
            - trajs: list of T trajectory dictionaries, each with
                'obs_times': (num_obs,) strictly increasing observation times in [0, end_time]
                'Y_obs':     (num_obs, state_dim) the states observed at those times
              Other entries are ignored, so the dictionaries of the data loaders can be passed as they are.
            - end_time: end of the time span [0, end_time], shared by every trajectory.
            - resample_obs: how the data misfit term is formed.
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
        self.layer_sizes = layer_sizes
        if self.layer_sizes[0] != self.state_dim or self.layer_sizes[-1] != self.state_dim:
            raise ValueError(
                f"layer_sizes[0] and layer_sizes[-1] must equal state_dim ({self.state_dim}); got {self.layer_sizes}."
            )
        self.l2_reg_param = l2_reg_param
        self.state_lower_bound = state_lower_bound
        self.state_upper_bound = state_upper_bound
        self.param_lower_bound = param_lower_bound
        self.param_upper_bound = param_upper_bound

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

        '''DESIGN CHOICE: Y_star (and its initial guess Y_init) is one array stacked over trajectories, (total_colloc_nodes, state_dim).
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
        self.y0 = np.array([Y[0] for Y in self.Y_ref]) # (T, D) - value each trajectory's first node is pinned to

        # --------- IRRDC: every trajectory shares the same residual-evaluation grid on [0, end_time] --------------- 
        self.transcription_method = transcription_method
        if self.transcription_method == 'irrdc':
            if irrdc_param is None or num_res_eval_nodes is None:
                raise ValueError("Need to set hyperparameter irrdc_param and num_res_eval_nodes for irrdc method.")
            self.num_res_eval_nodes = num_res_eval_nodes
            self.res_eval_grid = bary.res_eval_grid
            self.L_res = bary.L_res # (M, N) interpolant-evaluation matrix, local to one trajectory
            self.D_res = bary.D_res # (M, N) residual-differentiation matrix, local to one trajectory
            self.irrdc_param = irrdc_param # regularisation hyperparameter for residual penalty term
            self.quadrature_ws = bary.quadrature_ws # (M,) quadrature weights, shared by every trajectory
            self.total_res_nodes = self.num_traj * self.num_res_eval_nodes

        self.model = pyo.ConcreteModel()
        self.build_model()

    # ------------------------------ BASE MODEL BUILDING METHODS ------------------------------- #

    def initialise_weight(self, shape):
        '''Xavier initialisation of a weight matrix as pyomo Var'''
        W = self.rng.standard_normal(shape) * np.sqrt(2 / (shape[0] + shape[1]))
        def init_rule(model, i, j):
            return W[i-1, j-1]  # W is a 0-indexed ndarray
        return init_rule

    def initialise_bias(self, shape):
        '''Zero initialisation of a bias vector as pyomo Var'''
        b = np.zeros(shape)
        def init_rule(model, i, j):
            return b[0, i-1] # b is a 0-indexed ndarray
        return init_rule

    def initialise_colloc_diff_matrix(self):
        '''Initialisation of the (local, per-trajectory) collocation-barycentric differentiation
        matrix as a pyomo Param. This N x N matrix is repeated for every trajectory of the
        block-diagonal differentiation operator.'''
        def init_rule(model, n, n_prime):
            return self.D_colloc[n-1, n_prime-1]  # self.D_colloc is a 0-indexed ndarray
        return init_rule

    def initialise_interpolant_eval_matrix(self):
        '''Initialisation of the (local, per-trajectory) interpolant evaluation matrix as a pyomo Param.'''
        def init_rule(model, m, n):
            return self.L_res[m-1, n-1] # self.L_res is a 0-indexed ndarray
        return init_rule

    def initialise_res_diff_matrix(self):
        '''Initialisation of the (local, per-trajectory) residual-evaluation differentiation matrix as a pyomo Param.'''
        def init_rule(model, m, n):
            return self.D_res[m-1, n-1] # self.D_res is a 0-indexed ndarray
        return init_rule

    def initialise_Y_star(self):
        '''Initialisation of the approximate state trajectory Y_star as a pyomo Var: the data on the
        collocation nodes, by cubic spline (resample_obs=True) or linear interpolation (False).'''
        def init_rule(model, g, d):
            return self.Y_init[g-1, d-1]
        return init_rule

    def single_traj_objective_rule(self, model, traj):
        '''L_t(Y_t, theta) for trajectory traj: data misfit + lambda ||theta||_2^2, with the misfit
            resample_obs=False: (1/n_obs,t) sum_i ||y~_t(s_i) - y_ref,t,i||^2, y~_t(s_i) = L_obs[t][i] . Y_t  (s_i = obs_times[t][i])
            resample_obs=True:  (1/N) ||Y_t - Y_ref,t||_F^2  (node by node)
        n_obs,t, the observation times and L_obs are those of trajectory t (num_obs_per_traj[traj], obs_times[traj], L_obs[traj]).
        Y_ref is the reference data: the raw observations (False) or the observations resampled onto the nodes (True).
        The two coincide when every observation time is a collocation node.
        '''
        N = self.num_colloc_nodes
        offset = traj * N  # global 1-index of this trajectory's first node, minus 1

        if self.resample_obs:
            mse = (1 / N) * sum(
                (model.Y_star[offset + n, d] - self.Y_ref[traj][n-1, d-1])**2
                for n in model.nloc
                for d in model.d
            )
        else:
            L_obs = self.L_obs[traj] # this trajectory's (num_obs, N) evaluation matrix
            mse = (1 / self.num_obs_per_traj[traj]) * sum(
                (sum(L_obs[i, j-1] * model.Y_star[offset + j, d] for j in model.nloc if L_obs[i, j-1] != 0.0)
                 - self.Y_ref[traj][i, d-1])**2
                for i in range(self.num_obs_per_traj[traj])
                for d in model.d
            )

        # Regularised L2 norm term: lambda * ||theta||_2^2 (theta is shared across trajectories)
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

        return mse + self.l2_reg_param * l2_norm

    def dc_objective_rule(self, model):
        return sum(self.single_traj_objective_rule(model, traj) for traj in range(self.num_traj))

    def irrdc_objective_rule(self, model, nn_output_res):
        '''Returns the objective function for IRR-DC: the single-trajectory IRR-DC objective summed over the T trajectories.'''
        reg_mse = self.dc_objective_rule(model)

        # Residual penalty term: (1 / (2 * mu)) * sum_t sum_m(w_m * ||r_t,m||_2^2). Summing over every
        # global residual node r is the sum over trajectories; w is the same per trajectory, hence the local index.
        M = self.num_res_eval_nodes
        residual_penalty = (1 / (2 * self.irrdc_param)) * sum(
            self.quadrature_ws[(r - 1) % M] * (model.ode_lhs_res[r, d] - nn_output_res[r-1, d-1])**2
            for r in model.m
            for d in model.d
        )

        return reg_mse + residual_penalty

    def build_model(self):

        # ------------ SETS ------------
        self.model.l = pyo.RangeSet(len(self.layer_sizes) - 1)  # n layers -> n-1 W matrices / b vectors
        self.model.n = pyo.RangeSet(self.total_colloc_nodes)           # ALL collocation nodes across every trajectory
        self.model.d = pyo.RangeSet(self.state_dim)
        self.model.nloc = pyo.RangeSet(self.num_colloc_nodes)   # local node index within a trajectory
        if self.transcription_method == 'irrdc':
            self.model.m = pyo.RangeSet(self.total_res_nodes)          # ALL residual eval nodes across every trajectory
            self.model.mloc = pyo.RangeSet(self.num_res_eval_nodes)    # local residual eval node index within a trajectory

        # ----- DECISION VARIABLES -----
        # Approximate state trajectory over all stacked nodes
        self.model.Y_star = pyo.Var(
            self.model.n,
            self.model.d,
            domain=pyo.Reals,
            initialize=self.initialise_Y_star(),
            bounds=(self.state_lower_bound, self.state_upper_bound)
        )

        # Shared NN parameters (one f_theta for all trajectories)
        self.model.Ws = pyo.Block(self.model.l)
        self.model.bs = pyo.Block(self.model.l)
        for l in self.model.l:
            self.model.Ws[l].W = pyo.Var(
                {i for i in range(1, self.layer_sizes[l-1] + 1)},  # self.layer_sizes is 0-indexed list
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

        #------ INITIAL CONDITION CONSTRAINTS (one per trajectory) ------
        # Each trajectory's first node (offset+1 for trajectory traj, offset = traj*N) is pinned to its
        # initial condition self.y0[traj]: the first observation, or the spline value at t=0 if resample_obs.
        self.model.initial_condition = pyo.ConstraintList()
        for traj in range(self.num_traj):
            offset = traj * self.num_colloc_nodes
            for d in self.model.d:
                self.model.initial_condition.add(self.model.Y_star[offset + 1, d] == float(self.y0[traj, d-1]))

        # --------- COLLOCATION CONSTRAINT --------
        # Local (per-trajectory) differentiation matrix as a pyomo Param
        self.model.D_colloc = pyo.Param(
            self.model.nloc,
            self.model.nloc,
            domain=pyo.Reals,
            initialize=self.initialise_colloc_diff_matrix()
        )

        # LHS of ODE_colloc (dY_star/dt) as pyomo expressions -- BLOCK DIAGONAL: the derivative at a
        # global node uses ONLY its own trajectory's nodes. A single-trajectory model would sum over all of
        # model.n; here we sum over the nodes of the node's own trajectory.
        def ode_lhs_colloc_rule(model, g, d):
            traj = (g - 1) // self.num_colloc_nodes     # trajectory (0-indexed)
            nloc = (g - 1) % self.num_colloc_nodes + 1  # local node within the trajectory (1-indexed)
            offset = traj * self.num_colloc_nodes
            return sum(model.Y_star[offset + j, d] * model.D_colloc[nloc, j] for j in model.nloc)
        self.model.ode_lhs_colloc = pyo.Expression(self.model.n, self.model.d, rule=ode_lhs_colloc_rule)

        # Output of the shared NN at every (stacked) collocation node
        nn_output_colloc = self.nn_feedforward_pyo(self.model.Y_star, self.total_colloc_nodes)

        #----- INTEGRATED RESIDUAL OBJECTIVE -------
        if self.transcription_method == 'irrdc':
            # Local (per-trajectory) M x N interpolation / differentiation matrices as pyomo Params
            self.model.L_res = pyo.Param(
                self.model.mloc,
                self.model.nloc,
                domain=pyo.Reals,
                initialize=self.initialise_interpolant_eval_matrix()
            )
            self.model.D_res = pyo.Param(
                self.model.mloc,
                self.model.nloc,
                domain=pyo.Reals,
                initialize=self.initialise_res_diff_matrix()
            )

            # LHS of ODE_res (dinterpolant/dt) and the interpolant Y_res at each global residual node --
            # BLOCK DIAGONAL: both use ONLY the collocation nodes of the residual node's own trajectory.
            def ode_lhs_res_rule(model, r, d):
                traj = (r - 1) // self.num_res_eval_nodes       # trajectory (0-indexed)
                mloc = (r - 1) % self.num_res_eval_nodes + 1  # local residual node within the trajectory (1-indexed)
                offset = traj * self.num_colloc_nodes
                return sum(model.D_res[mloc, j] * model.Y_star[offset + j, d] for j in model.nloc)
            self.model.ode_lhs_res = pyo.Expression(self.model.m, self.model.d, rule=ode_lhs_res_rule)

            def Y_res_rule(model, r, d):
                traj = (r - 1) // self.num_res_eval_nodes
                mloc = (r - 1) % self.num_res_eval_nodes + 1
                offset = traj * self.num_colloc_nodes
                return sum(model.L_res[mloc, j] * model.Y_star[offset + j, d] for j in model.nloc)
            self.model.Y_res = pyo.Expression(self.model.m, self.model.d, rule=Y_res_rule)

            # Output of the shared NN at every (stacked) residual evaluation node
            nn_output_res = self.nn_feedforward_pyo(self.model.Y_res, self.total_res_nodes)

        else:
            nn_output_res = None

        # Build Pyomo objective and constraints based on transcription method used
        self.build_objective(nn_output_res)
        self.build_constraints(nn_output_colloc)

    def build_objective(self, nn_output_res):
        if self.transcription_method == 'dc':
            self.model.obj = pyo.Objective(rule=lambda m: self.dc_objective_rule(m), sense=pyo.minimize)

        elif self.transcription_method == 'irrdc' and nn_output_res is not None:
            self.model.obj = pyo.Objective(rule=lambda m: self.irrdc_objective_rule(m, nn_output_res), sense=pyo.minimize)

    def build_constraints(self, nn_output_colloc):
        # ODE equality constraint dY_star/dt = NN(Y_star) at every node EXCEPT each trajectory's
        # first node (whose value is already pinned by that trajectory's initial-condition constraint).
        self.model.ode = pyo.ConstraintList()
        for g in range(1, self.total_colloc_nodes + 1):
            if (g - 1) % self.num_colloc_nodes == 0:
                continue  # first node of a trajectory -> initial condition, skip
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
                    if l == 1:  # if at first hidden layer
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
        '''Fix values of vars in pyomo model'''
        self.model.Y_star.fix()
        for l in self.model.l:
            self.model.Ws[l].W.fix()
            self.model.bs[l].b.fix()

    def solve_model(self, solver_options: dict):
        '''
        Solve the monolithic Pyomo model using the IPOPT solver.
        
        Returns:
            self.last_solve_info dict.
        '''
        # IPOPT runs as a separate process and inherits this environment. A single OpenMP thread avoids the segfault of
        # the HSL ma97 linear solver seen on the local machine. setdefault keeps a value that is already set in the shell.
        os.environ.setdefault("OMP_NUM_THREADS", "1")

        # set up IPOPT solver 
        solver = pyo.SolverFactory("ipopt", executable="/usr/local/bin/ipopt")

        # Every key in solver_options is forwarded to IPOPT (max_iter, tol, acceptable_*, print_level, ...);
        # everything else is read from the option file below - don't also set a solver_options key there: the file's
        # value would win. print_level is not in the file: without a solver_options value IPOPT uses its default of 5
        # (the full iteration log, shown because the solve is run with tee=True).
        for key, value in solver_options.items():
            solver.options[key] = value
        repo_root = Path(__file__).resolve().parents[3]  # .../CNODE
        option_path = repo_root / "ipopt.opt"
        if not option_path.exists():
            raise FileNotFoundError(f"IPOPT option file not found at {option_path}")
        solver.options["option_file_name"] = str(option_path)

        t0 = time.perf_counter()
        # load_solutions=True lets Pyomo load the solution straight into the model on success.
        # Wrapped in try/except so a genuinely failed solve does not raise. NOTE: with
        # load_solutions=True Pyomo EMPTIES result.solution after loading, so success must be
        # judged from the solver status / termination condition, NOT len(result.solution).
        result = None
        try:
            result = solver.solve(self.model, tee=True, load_solutions=True)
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
            print(f"Monolithic solve raised {type(exc).__name__}: {exc}.")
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
        }

        if solution_loaded:
            self.freeze_vars()
            print("Monolithic solve loaded (status={}, termination={}); NN parameters frozen.".format(
                status, termination))
        else:
            print("Monolithic solve returned no usable solution (status={}, termination={}).".format(
                status, termination))

        return self.last_solve_info


    # ------------------------------ DIAGNOSTIC METHODS ------------------------------- #

    def check_param_values(self):
        '''Print summary statistics for NN parameters.'''
        for l in self.model.l:
            W = self.pyomo_var_to_numpy(self.model.Ws[l].W, (self.layer_sizes[l-1], self.layer_sizes[l]))
            b = self.pyomo_var_to_numpy(self.model.bs[l].b, (1, self.layer_sizes[l]))
            print(f"Layer {l}: W range [{W.min():.4f}, {W.max():.4f}], |W| mean {np.abs(W).mean():.4f}")
            print(f"Layer {l}: b range [{b.min():.4f}, {b.max():.4f}], |b| mean {np.abs(b).mean():.4f}")


    # ---------------------------- PREDICTION METHODS -------------------------------- #

    def pyomo_var_to_numpy(self, pyo_obj, shape):
        '''Copy pyo_obj (a Pyomo Var/Param/Expression) into a numpy ndarray.'''
        return np.array([[pyo.value(pyo_obj[i, j]) for j in range(1, shape[1]+1)] for i in range(1, shape[0]+1)])

    def convert_weights(self):
        return [self.pyomo_var_to_numpy(self.model.Ws[l].W, (self.layer_sizes[l-1], self.layer_sizes[l])) for l in self.model.l]

    def convert_biases(self):
        return [self.pyomo_var_to_numpy(self.model.bs[l].b, (1, self.layer_sizes[l])) for l in self.model.l]

    def nn_prediction(self, t, y_0, Ws, bs):
        y_0 = y_0.reshape(1, -1)  # reshape to row vector
        out = np.tanh(np.dot(y_0, Ws[0]) + bs[0])  # first hidden layer
        for W, b in zip(Ws[1:-1], bs[1:-1]):
            out = np.tanh(np.dot(out, W) + b)  # calc activation for hidden layer, move forward
        out = np.dot(out, Ws[-1]) + bs[-1]  # linear output layer

        return out.flatten()  # return 1D array for solve_ivp

    def get_predicted_trajectory(self,
            y_0, t_grid,
            method: str = 'RK45',
            rtol: float = 1e-3,
            atol: float = 1e-6,
            max_step: float = np.inf
    ):
        '''
        Predict state trajectory over t_grid via forward integration of the trained NN using scipy.solve_ivp.
        '''
        if t_grid.ndim != 1 or t_grid.size < 2:
            raise ValueError(f"t_grid must be a 1D array with >=2 points; got shape {t_grid.shape}.")
        if not np.all(np.isfinite(t_grid)):
            raise ValueError("t_grid must contain only finite values.")
        if np.any(np.diff(t_grid) <= 0):
            raise ValueError("t_grid must be strictly increasing (solve_ivp expects monotone time).")

        y_0 = np.asarray(y_0, dtype=float)
        if y_0.ndim != 1:
            raise ValueError(f"y_0 must be 1D; got shape {y_0.shape}.")
        if hasattr(self, 'state_dim') and y_0.shape[0] != self.state_dim:
            raise ValueError(f"y_0 has length {y_0.shape[0]} but state_dim is {self.state_dim}.")
        if not np.all(np.isfinite(y_0)):
            raise ValueError("y_0 must contain only finite values.")

        Ws = self.convert_weights()
        bs = self.convert_biases()

        predicted_trajectory = solve_ivp(
            fun=self.nn_prediction,
            t_span=(t_grid[0], t_grid[-1]),
            y0=y_0,
            t_eval=t_grid,
            method=method,
            rtol=rtol, 
            atol=atol,
            max_step=max_step,
            args=(Ws, bs)
        )

        if not predicted_trajectory.success:
            raise RuntimeError("solve_ivp failed: " f"status={predicted_trajectory.status}, message={predicted_trajectory.message}")

        return predicted_trajectory.y.T

    def compute_prediction_mse(self,
            trajs: list[dict],
            method='RK45',
            rtol=1e-3,
            atol=1e-6,
            max_step=np.inf,
            return_range=False
    ):
        '''
        Mean / std over trajectories of the per-trajectory MSE of the trained network's forward prediction.
        Each trajectory is integrated from its own first observation and compared with its observations at its
        own observation times, so trajectories may differ in their observation times and number of observations.
        The MSE of one trajectory is the mean over its (observation time, state) entries; every trajectory then
        counts equally in the mean / std, however many observations it has (as in ADMM.compute_prediction_mse).
        If return_range=True, also returns the (min, max) per-trajectory MSE, i.e. (mean, std, mse_min, mse_max).
        Returns nan(s) if any forward solve fails.

        Args:
            trajs: list of trajectory dictionaries (train or test set), each with
                'obs_times': (num_obs,) strictly increasing observation times, num_obs >= 2
                'Y_obs':     (num_obs, state_dim) the states observed at those times
              Other entries are ignored, as in the constructor.
        '''
        if not isinstance(trajs, (list, tuple)) or not all(isinstance(tr, dict) for tr in trajs):
            raise TypeError(
                "compute_prediction_mse takes a list of trajectory dicts with 'obs_times' and 'Y_obs' "
                "(not a shared time grid and a (num_traj, num_obs, state_dim) array)."
            )
        if len(trajs) == 0:
            raise ValueError("trajs is empty.")
        nan_out = (np.nan, np.nan, np.nan, np.nan) if return_range else (np.nan, np.nan)
        per_traj = []
        for tr in trajs:
            t_obs, Y_obs = np.asarray(tr['obs_times'], dtype=float), np.asarray(tr['Y_obs'], dtype=float)
            try:
                pred = self.get_predicted_trajectory(Y_obs[0], t_obs, method, rtol, atol, max_step)
            except RuntimeError:
                return nan_out
            per_traj.append(np.mean((pred - Y_obs) ** 2))
        per_traj = np.asarray(per_traj, dtype=float)
        mean, std = float(per_traj.mean()), float(per_traj.std())
        if return_range:
            return mean, std, float(per_traj.min()), float(per_traj.max())
        return mean, std
