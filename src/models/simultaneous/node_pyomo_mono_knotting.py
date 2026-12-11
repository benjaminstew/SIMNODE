"""
Monolithic training of a collocation-based Neural ODE over T independent observed trajectories of
the target dynamical system, stitched together into a single NLP, with pseudospectral (PS) knotting
at known discontinuities (Ross & Fahroo, JGCD 27(3), 2004).
The NLP is block diagonal: each phase of each trajectory has its own set of variables and constraints,
and the coupling is only through the shared NN parameters and the knot conditions between consecutive phases.

The data are passed as one dictionary per trajectory, so trajectories may have different observation times
and numbers of observations.

KNOTTING: each trajectory is split at its knot times tau_1 < ... < tau_K (known a priori) into K+1 phases. Every phase gets
its own collocation grid, with its own number of nodes. The state jumps there are 'hard knots': the last node of phase p-1 (x^-) and the first node of phase p (x^+) sit at the same
time tau_p but are distinct variables, linked by the event (knotting) condition - x^+ = x^- + a_p e_jump.
knot_type chooses how that condition enters the NLP:
    'constraint'  an equality constraint (the hard knot above)
    'penalty'     no knot constraint; the objective gains knot_penalty_param * sum_knots ||x^+ - x^- - a_p e_jump||^2
                  (a soft knot: the first node of every later phase is then a free variable)
The phases and their node counts are not chosen here: knotting.build_knotted_trajectories() builds them from the benchmark data
and returns the trajectory dictionaries this model takes.

Code that is not marked KNOTTING follows node_pyomo_mono.py.
"""
import os
import time
import warnings
from pathlib import Path
import numpy as np
from scipy.integrate import solve_ivp
import pyomo.environ as pyo
from pyomo.opt import SolverStatus, TerminationCondition
from pyomo.common.errors import ApplicationError
from src.models.simultaneous.barycentric_lagrange_collocation import BarycentricInterpolation

class KnottedNODEPyomo:
    """
    Monolithic Pyomo model to train a single collocation-based Neural ODE jointly over T
    trajectories with the IPOPT solver, using block-diagonal NLP structure, with a knot at every state jump
    (knot_type: a hard constraint, or a quadratic penalty in the objective).
    """
    def __init__(self,
            trajs: list[dict],
            layer_sizes: list,
            state_lower_bound: float, state_upper_bound: float,
            param_lower_bound: float, param_upper_bound: float,
            l2_reg_param: float,
            jump_state_idx: int = 0,
            knot_type: str = 'constraint',
            knot_penalty_param: float = 0.1,
            seed: int = None,
            transcription_method: str = 'dc',
            irrdc_param: float = None,
            num_res_eval_nodes: int = None
    ):
        '''
        Args:
            - trajs: list of T trajectory dictionaries, KNOTTING: as returned by knotting.build_knotted_trajectories(), each with
                'Y_obs':     (num_obs, state_dim) the states observed at obs_times
                'traj_id':   the trajectory's label
                'end_time':  end of the trajectory's time span [0, end_time]
                'obs_times': (num_obs,) strictly increasing observation times in [0, end_time]
                'phases':    KNOTTING: list of the trajectory's K+1 phases, in time order, each a dictionary with
                             't0', 't1' (the phase interval), 'jump' (amount added to state jump_state_idx at t0;
                             None for the first phase), 'obs_idx' (indices into obs_times of its observations) and
                             'num_colloc_nodes' (collocation nodes of the phase, at least 3).
                             The start of every phase after the first is a state jump (hard knot), strictly inside (0, end_time).
            - jump_state_idx: KNOTTING: 0-based column of Y_obs that the knot amount is added to.
            - knot_type: KNOTTING: 'constraint' (default) imposes the knot condition x^+ = x^- + a e_jump as an equality
                constraint; 'penalty' builds no knot constraint and adds knot_penalty_param * sum_knots ||x^+ - x^- - a e_jump||^2
                to the objective instead.
            - knot_penalty_param: KNOTTING: weight of that penalty (> 0); only read when knot_type = 'penalty'. It is not
                divided by the number of observations, unlike the data misfit.

        The data misfit term fits each phase's collocation polynomial to the raw observations positioned at obs_times
        (resample_obs=False in node_pyomo_mono.py). Needs obs_times[0] == 0, because the initial condition is pinned to the
        first observation. KNOTTING: the observations are never resampled onto the collocation nodes, so there is no
        resample_obs argument: a phase can hold a single observation, has none at its start, and a spline must not cross a knot.
        '''
        self.rng = np.random.default_rng(seed) # if seed = None -> nondeterministic; int -> reproducible

        '''DESIGN CHOICE: the data are per-trajectory dictionaries, so trajectories may differ in their observation times and
        number of observations.
        end_time, obs_times, Y_obs, num_obs_per_traj, L_obs, obs_phase and Y_ref are held per trajectory (as lists, indexed by trajectory).
        KNOTTING: phases differ in length and in number of nodes, so the collocation grid, D_colloc (and the IRR-DC matrices) are
        held per phase (as lists, indexed by phase) instead of being shared.'''
        self.trajs = trajs
        self.num_traj = len(trajs)
        if self.num_traj == 0:
            raise ValueError("trajs is empty.")
        self.obs_times = [np.asarray(tr['obs_times'], dtype=float) for tr in trajs] # per trajectory: (num_obs,)
        self.Y_obs = [np.asarray(tr['Y_obs'], dtype=float) for tr in trajs]         # per trajectory: (num_obs, D)
        self.num_obs_per_traj = [Y.shape[0] for Y in self.Y_obs]                    # per trajectory: number of observations
        self.state_dim = self.Y_obs[0].shape[-1]
        self.end_time = [float(tr['end_time']) for tr in trajs]                     # per trajectory: end of its time span
        for traj in range(self.num_traj):
            Y, t = self.Y_obs[traj], self.obs_times[traj]
            tol = 1e-9 * max(1.0, abs(self.end_time[traj])) # absorbs rounding in how obs_times / end_time were computed
            if Y.ndim != 2 or Y.shape[1] != self.state_dim:
                raise ValueError(f"trajectory {traj}: Y_obs must be 2D (num_obs, {self.state_dim}); got {Y.shape}.")
            if t.ndim != 1 or t.shape[0] != Y.shape[0]:
                raise ValueError(f"trajectory {traj}: obs_times length must match the number of rows of Y_obs.")
            if self.state_dim > Y.shape[0]:
                warnings.warn("Y_obs should be structured such that each row represents an observation time.")
            if np.any(np.diff(t) <= 0) or t[0] < -tol or t[-1] > self.end_time[traj] + tol:
                raise ValueError(
                    f"trajectory {traj}: obs_times must be strictly increasing and lie inside [0, end_time] = [0, {self.end_time[traj]}]; "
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
        # KNOTTING: the state the knot amounts are added to
        if not 0 <= jump_state_idx < self.state_dim:
            raise ValueError(f"jump_state_idx must be in [0, {self.state_dim}); got {jump_state_idx}.")
        self.jump_state_idx = jump_state_idx
        # KNOTTING: how the knot condition enters the NLP
        if knot_type not in ('constraint', 'penalty'):
            raise ValueError(f"knot_type must be 'constraint' or 'penalty'; got {knot_type!r}.")
        if knot_type == 'penalty' and (knot_penalty_param is None or knot_penalty_param <= 0):
            raise ValueError(f"knot_type='penalty' needs knot_penalty_param > 0; got {knot_penalty_param!r}.")
        self.knot_type = knot_type
        self.knot_penalty_param = knot_penalty_param

        for traj in range(self.num_traj):
            if self.obs_times[traj][0] != 0.0:
                raise ValueError(
                    f"trajectory {traj}: the first observation must be at t = 0.0 "
                    f"(the initial condition is pinned to it); got obs_times[0] = {self.obs_times[traj][0]}."
                )

        # KNOTTING - phases: one entry per (trajectory, phase), stacked trajectory by trajectory.
        # Phase p of a trajectory is [tau_p, tau_p+1], with tau_0 = 0 and tau_K+1 = end_time. Each entry is the phase's own
        # dictionary plus 'traj', 'phase' (p) and 'prev' (index in self.phases of the previous phase; None for p = 0).
        self.phases = []
        self.phase_num_nodes = [] # per phase: number of collocation nodes
        for traj, tr in enumerate(trajs):
            first_phase = len(self.phases)
            for p, ph in enumerate(tr['phases']):
                if ph['num_colloc_nodes'] < 3:
                    raise ValueError("num_colloc_nodes (per phase) must be at least 3.")
                self.phases.append({**ph, 'traj': traj, 'phase': p, 'prev': first_phase + p - 1 if p > 0 else None})
                self.phase_num_nodes.append(int(ph['num_colloc_nodes']))
        self.num_phases = len(self.phases)
        self.total_colloc_nodes = sum(self.phase_num_nodes)
        # KNOTTING - bookkeeping of the stacked nodes (all 0-indexed): phase 'phase' owns the phase_num_nodes[phase] consecutive
        # rows starting at phase_offset[phase]; row g is local node node_local[g] of phase node_phase[g].
        self.phase_offset = [sum(self.phase_num_nodes[:phase]) for phase in range(self.num_phases)]
        self.node_phase = [phase for phase in range(self.num_phases) for _ in range(self.phase_num_nodes[phase])]
        self.node_local = [nloc for phase in range(self.num_phases) for nloc in range(self.phase_num_nodes[phase])]

        # initialise the collocation grid of every phase
        # KNOTTING: one grid on [t0, t1] and one D_colloc per phase (D_colloc scales with 2 / (t1 - t0))
        self.phase_bary = []  # per phase: the BarycentricInterpolation (kept to evaluate the interpolant at other times)
        self.colloc_grid = [] # per phase: (N,) colloc_grid[0] == t0, colloc_grid[-1] == t1  (N = the phase's number of nodes)
        self.D_colloc = []    # per phase: (N, N) local differentiation matrix
        for phase, ph in enumerate(self.phases):
            bary = BarycentricInterpolation(
                ph['t0'], ph['t1'],
                self.phase_num_nodes[phase],
                transcription_method=transcription_method,
                num_res_eval_nodes=num_res_eval_nodes
            )
            self.phase_bary.append(bary)
            self.colloc_grid.append(bary.colloc_grid)
            self.D_colloc.append(bary.D_colloc)

        '''DESIGN CHOICE: Y_star (and its initial guess Y_init) is one array stacked over phases, (total_colloc_nodes, state_dim).
        A single phase owns consecutive rows (see phase_offset above), and the phases of one trajectory are consecutive.
        Each phase keeps its own variables; stacking is only bookkeeping'''
        # per trajectory: num_obs rows - row i holds the values at obs_times[i] of the Lagrange basis of the phase observation i
        # lies in, so its length is that phase's number of nodes. KNOTTING: obs_phase[traj][i] is that phase (an observation
        # at a knot time is the pre-jump value x^-, so it lies in the phase that ends there).
        self.obs_phase = [np.full(num_obs, -1, dtype=int) for num_obs in self.num_obs_per_traj] # per trajectory: (num_obs,)
        self.L_obs = [[None] * num_obs for num_obs in self.num_obs_per_traj]
        for phase, ph in enumerate(self.phases):
            traj, obs_idx = ph['traj'], ph['obs_idx']
            self.obs_phase[traj][obs_idx] = phase
            for i, row in zip(obs_idx, self.phase_bary[phase].compute_obs_eval_matrix(self.obs_times[traj][obs_idx])):
                self.L_obs[traj][i] = row
        for traj in range(self.num_traj):
            if np.any(self.obs_phase[traj] < 0):
                raise ValueError(
                    f"trajectory {traj}: observations at times {self.obs_times[traj][self.obs_phase[traj] < 0]} lie in no phase of "
                    f"[0, end_time] = [0, {self.end_time[traj]}]."
                )
        self.Y_ref = self.Y_obs # per trajectory: (num_obs, D) - reference data for the misfit: the raw observations, at obs_times
        # Initial guess: piecewise-linear interpolation of the observations onto the nodes.
        # KNOTTING: phase by phase, never across a knot.
        self.Y_init = self._initial_trajectory_guess()
        self.y0 = np.array([Y[0] for Y in self.Y_ref]) # (T, D) - value each trajectory's first node is pinned to

        # --------- IRRDC: KNOTTING: every phase has its own residual-evaluation grid on [t0, t1] ---------------
        self.transcription_method = transcription_method
        if self.transcription_method not in ('dc', 'irrdc'):
            raise ValueError(f"transcription_method must be 'dc' or 'irrdc'; got {transcription_method!r}.")
        if self.transcription_method == 'irrdc':
            if irrdc_param is None or num_res_eval_nodes is None:
                raise ValueError("Need to set hyperparameter irrdc_param and num_res_eval_nodes for irrdc method.")
            self.num_res_eval_nodes = num_res_eval_nodes # residual-evaluation nodes PER PHASE (M)
            self.res_eval_grid = [bary.res_eval_grid for bary in self.phase_bary]   # per phase: (M,)
            self.L_res = [bary.L_res for bary in self.phase_bary] # per phase: (M, N) interpolant-evaluation matrix
            self.D_res = [bary.D_res for bary in self.phase_bary] # per phase: (M, N) residual-differentiation matrix
            self.irrdc_param = irrdc_param # regularisation hyperparameter for residual penalty term
            self.quadrature_ws = [bary.quadrature_ws for bary in self.phase_bary]   # per phase: (M,) quadrature weights, sum to t1 - t0
            self.total_res_nodes = self.num_phases * self.num_res_eval_nodes

        self.model = pyo.ConcreteModel()
        self.build_model()

    # ------------------------------ KNOTTING: PHASE / DATA HELPERS ------------------------------- #

    def _initial_trajectory_guess(self):
        '''(total_colloc_nodes, D) initial values for Y_star. Each phase is initialised by linear interpolation
        of that phase's own observations, anchored at the phase's start value: the first observation for phase 0, and the
        previous phase's end guess plus the knot amount for later phases. So the guess already satisfies the
        initial-condition constraints and the knot conditions (the knot penalty starts at zero) and never interpolates across a jump.'''
        Y_init = np.empty((self.total_colloc_nodes, self.state_dim), dtype=float)
        for phase, ph in enumerate(self.phases):
            t, Y = self.obs_times[ph['traj']], self.Y_obs[ph['traj']]
            offset = self.phase_offset[phase]
            if ph['prev'] is None:
                start = Y[0].copy() # initial state = first observation
            else:
                start = Y_init[offset - 1].copy() # the previous phase's last node is the row before this phase's first
                start[self.jump_state_idx] += ph['jump']
            idx = [i for i in ph['obs_idx'] if t[i] > ph['t0']]
            t_pts = np.concatenate([[ph['t0']], t[idx]])
            Y_pts = np.vstack([start, Y[idx]]) if idx else start[None, :]
            for d in range(self.state_dim):
                Y_init[offset:offset + self.phase_num_nodes[phase], d] = np.interp(self.colloc_grid[phase], t_pts, Y_pts[:, d]) # constant beyond the last obs
        return np.clip(Y_init, self.state_lower_bound, self.state_upper_bound)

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

    def initialise_Y_star(self):
        '''Initialisation of the approximate state trajectory Y_star as a pyomo Var: the data on the
        collocation nodes, by linear interpolation phase by phase.'''
        def init_rule(model, g, d):
            return self.Y_init[g-1, d-1]
        return init_rule

    def single_traj_objective_rule(self, model, traj):
        '''L_t(Y_t, theta) for trajectory traj: data misfit + lambda ||theta||_2^2, with the misfit
            (1/n_obs,t) sum_i ||y~_t(s_i) - y_ref,t,i||^2, y~_t(s_i) = L_obs[t][i] . Y_t,p(i)  (s_i = obs_times[t][i])
        n_obs,t, the observation times and L_obs are those of trajectory t (num_obs_per_traj[traj], obs_times[traj], L_obs[traj]).
        Y_ref is the reference data: the raw observations.
        KNOTTING: Y_t,p(i) are the node values of the phase p(i) = obs_phase[t][i] that observation i lies in.
        '''
        # KNOTTING: per observation, global 1-index of the first node of the observation's phase, minus 1
        offset = [self.phase_offset[phase] for phase in self.obs_phase[traj]]

        L_obs = self.L_obs[traj] # this trajectory's evaluation rows: L_obs[i] has one entry per node of observation i's phase
        mse = (1 / self.num_obs_per_traj[traj]) * sum(
            (sum(L_obs[i][j-1] * model.Y_star[offset[i] + j, d] for j in range(1, len(L_obs[i]) + 1) if L_obs[i][j-1] != 0.0)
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

    def knot_residual(self, model, phase, d):
        '''KNOTTING: residual of the knot condition at the start of phase 'phase' (not a trajectory's first), state d (1-indexed):
        x^+ - x^- - a e_jump, zero when the knot condition holds. x^+ is the phase's first node and x^- the previous phase's
        last node, which is the row before it in the stacked Y_star.'''
        offset = self.phase_offset[phase]
        jump = self.phases[phase]['jump'] if (d - 1) == self.jump_state_idx else 0.0
        return model.Y_star[offset + 1, d] - model.Y_star[offset, d] - jump

    def knot_penalty_rule(self, model):
        '''KNOTTING: knot_penalty_param * sum_knots ||x^+ - x^- - a e_jump||^2, over every knot of every trajectory.'''
        return self.knot_penalty_param * sum(
            self.knot_residual(model, phase, d)**2
            for phase, ph in enumerate(self.phases) if ph['prev'] is not None
            for d in model.d
        )

    def dc_objective_rule(self, model):
        obj = sum(self.single_traj_objective_rule(model, traj) for traj in range(self.num_traj))
        if self.knot_type == 'penalty' and self.num_phases > self.num_traj: # KNOTTING: soft knots (if there is any knot)
            obj = obj + self.knot_penalty_rule(model)
        return obj

    def irrdc_objective_rule(self, model, nn_output_res):
        '''Returns the objective function for IRR-DC: the single-trajectory IRR-DC objective summed over the T trajectories.'''
        reg_mse = self.dc_objective_rule(model)

        # Residual penalty term: (1 / (2 * mu)) * sum_phases sum_m(w_m * ||r_m||_2^2). Summing over every
        # global residual node r is the sum over phases (and so over trajectories).
        # KNOTTING: w is that of the residual node's own phase (it sums to the phase length).
        M = self.num_res_eval_nodes
        residual_penalty = (1 / (2 * self.irrdc_param)) * sum(
            self.quadrature_ws[(r - 1) // M][(r - 1) % M] * (model.ode_lhs_res[r, d] - nn_output_res[r-1, d-1])**2
            for r in model.m
            for d in model.d
        )

        return reg_mse + residual_penalty

    def build_model(self):

        # ------------ SETS ------------
        self.model.l = pyo.RangeSet(len(self.layer_sizes) - 1)  # n layers -> n-1 W matrices / b vectors
        self.model.n = pyo.RangeSet(self.total_colloc_nodes)           # ALL collocation nodes across every phase
        self.model.d = pyo.RangeSet(self.state_dim)
        if self.transcription_method == 'irrdc':
            self.model.m = pyo.RangeSet(self.total_res_nodes)          # ALL residual eval nodes across every phase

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

        #------ INITIAL CONDITION CONSTRAINTS (one per trajectory) + KNOT CONSTRAINTS (one per later phase) ------
        # Each trajectory's first node (offset+1 for its first phase, offset = phase_offset[phase]) is pinned to its
        # initial condition self.y0[traj]: the first observation.
        # KNOTTING: with knot_type = 'constraint', the first node of every later phase is tied to the last node of the
        # previous phase by the knot condition x^+ = x^- + a e_jump. With knot_type = 'penalty' there is no knot constraint
        # (model.knot does not exist): that node is a free variable and the knot condition is penalised in the objective.
        self.model.initial_condition = pyo.ConstraintList()
        if self.knot_type == 'constraint':
            self.model.knot = pyo.ConstraintList()
        for phase, ph in enumerate(self.phases):
            offset = self.phase_offset[phase]
            if ph['prev'] is None:
                for d in self.model.d:
                    self.model.initial_condition.add(self.model.Y_star[offset + 1, d] == float(self.y0[ph['traj'], d-1]))
            elif self.knot_type == 'constraint':
                for d in self.model.d:
                    self.model.knot.add(self.knot_residual(self.model, phase, d) == 0)

        # --------- COLLOCATION CONSTRAINT --------
        # LHS of ODE_colloc (dY_star/dt) as pyomo expressions -- BLOCK DIAGONAL: the derivative at a
        # global node uses ONLY its own phase's nodes (and its own phase's D_colloc). A single-trajectory
        # model would sum over all of model.n; here we sum over the nodes of the node's own phase.
        # KNOTTING: phases differ in their number of nodes, so D_colloc is not a (rectangular) pyomo Param: the
        # entries are read from the phase's own ndarray self.D_colloc[phase].
        def ode_lhs_colloc_rule(model, g, d):
            phase = self.node_phase[g - 1]      # phase (0-indexed)
            nloc = self.node_local[g - 1]       # local node within the phase (0-indexed)
            offset = self.phase_offset[phase]
            D_colloc = self.D_colloc[phase]     # (N, N) of this phase
            return sum(model.Y_star[offset + j, d] * float(D_colloc[nloc, j-1]) for j in range(1, D_colloc.shape[1] + 1))
        self.model.ode_lhs_colloc = pyo.Expression(self.model.n, self.model.d, rule=ode_lhs_colloc_rule)

        # Output of the shared NN at every (stacked) collocation node
        nn_output_colloc = self.nn_feedforward_pyo(self.model.Y_star, self.total_colloc_nodes)

        #----- INTEGRATED RESIDUAL OBJECTIVE -------
        if self.transcription_method == 'irrdc':
            # LHS of ODE_res (dinterpolant/dt) and the interpolant Y_res at each global residual node --
            # BLOCK DIAGONAL: both use ONLY the collocation nodes of the residual node's own phase.
            # KNOTTING: as for D_colloc, the (M, N) matrices D_res and L_res are read from the phase's own ndarrays.
            def ode_lhs_res_rule(model, r, d):
                phase = (r - 1) // self.num_res_eval_nodes    # phase (0-indexed)
                mloc = (r - 1) % self.num_res_eval_nodes      # local residual node within the phase (0-indexed)
                offset = self.phase_offset[phase]
                D_res = self.D_res[phase]                     # (M, N) of this phase
                return sum(float(D_res[mloc, j-1]) * model.Y_star[offset + j, d] for j in range(1, D_res.shape[1] + 1))
            self.model.ode_lhs_res = pyo.Expression(self.model.m, self.model.d, rule=ode_lhs_res_rule)

            def Y_res_rule(model, r, d):
                phase = (r - 1) // self.num_res_eval_nodes
                mloc = (r - 1) % self.num_res_eval_nodes
                offset = self.phase_offset[phase]
                L_res = self.L_res[phase]                     # (M, N) of this phase
                return sum(float(L_res[mloc, j-1]) * model.Y_star[offset + j, d] for j in range(1, L_res.shape[1] + 1))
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
        # ODE equality constraint dY_star/dt = NN(Y_star) at every node EXCEPT each phase's
        # first node (whose value is already pinned by the trajectory's initial-condition constraint
        # or, KNOTTING, by the phase's knot constraint). This keeps every phase square (N unknowns,
        # 1 + (N-1) equations per state); collocating at both nodes of a knot would be overdetermined.
        # KNOTTING: with knot_type = 'penalty' the first node of a later phase has no equation at all, so each such
        # phase has one free value per state (N unknowns, N-1 equations), held near the knot condition by the penalty.
        self.model.ode = pyo.ConstraintList()
        for g in range(1, self.total_colloc_nodes + 1):
            if self.node_local[g - 1] == 0:
                continue  # first node of a phase -> initial condition / knot (constraint or penalty), skip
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

    def get_knot_gaps(self):
        '''KNOTTING: (num_knots, D) residuals x^+ - x^- - a e_jump of the knot conditions at the current values of Y_star, one row
        per knot in phase order. Zero (to solver tolerance) with knot_type = 'constraint'; with 'penalty' they show how far
        the soft knots are from the knot condition. (0, D) if no trajectory has a knot.'''
        return np.array([[pyo.value(self.knot_residual(self.model, phase, d)) for d in self.model.d]
                         for phase, ph in enumerate(self.phases) if ph['prev'] is not None], dtype=float).reshape(-1, self.state_dim)

    def get_phase_solution(self, traj: int):
        '''KNOTTING: current Y_star values of trajectory traj, phase by phase: list of (grid (N,), Y (N, D)).
        Consecutive phases share their boundary time; the two values there are x^- and x^+.'''
        out = []
        for phase, ph in enumerate(self.phases):
            if ph['traj'] != traj:
                continue
            offset = self.phase_offset[phase]
            Y = np.array([[pyo.value(self.model.Y_star[offset + n, d]) for d in self.model.d]
                          for n in range(1, self.phase_num_nodes[phase] + 1)])
            out.append((self.colloc_grid[phase], Y))
        return out

    def evaluate_interpolant(self, traj: int, t_eval: np.ndarray):
        '''KNOTTING: evaluate trajectory traj's knotted interpolant at times t_eval (pre-jump value at a knot time).'''
        phase_solutions = self.get_phase_solution(traj)
        phase_idxs = [phase for phase, ph in enumerate(self.phases) if ph['traj'] == traj]
        t_eval = np.atleast_1d(np.asarray(t_eval, dtype=float))
        out = np.full((t_eval.size, self.state_dim), np.nan)
        for p, (grid, Y) in enumerate(phase_solutions):
            lo, hi = grid[0], grid[-1]
            mask = (t_eval > lo) & (t_eval <= hi) if p > 0 else (t_eval >= lo) & (t_eval <= hi)
            if mask.any():
                out[mask] = self.phase_bary[phase_idxs[p]].compute_obs_eval_matrix(t_eval[mask]) @ Y
        return out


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
            knot_times=(), knot_amounts=(),
            method: str = 'RK45',
            rtol: float = 1e-3,
            atol: float = 1e-6,
            max_step: float = np.inf
    ):
        '''
        Predict state trajectory over t_grid via forward integration of the trained NN using scipy.solve_ivp.
        KNOTTING: the integration is PIECEWISE: integrate up to each knot time, add the knot amount to the jump state,
        restart (exactly as FedBatchSim.integrate). A grid point that coincides with a knot time returns the
        PRE-jump state, matching how the data are recorded. With no knots this is a single solve_ivp.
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

        # KNOTTING: the knots strictly inside the span of t_grid, in time order
        knot_times = np.asarray(knot_times, dtype=float).ravel()
        knot_amounts = np.asarray(knot_amounts, dtype=float).ravel()
        if knot_times.shape != knot_amounts.shape:
            raise ValueError("knot_times and knot_amounts must have the same length.")
        order = np.argsort(knot_times)
        knot_times, knot_amounts = knot_times[order], knot_amounts[order]
        inside = (knot_times > t_grid[0]) & (knot_times < t_grid[-1])
        knot_times, knot_amounts = knot_times[inside], knot_amounts[inside]

        Ws = self.convert_weights()
        bs = self.convert_biases()

        # KNOTTING: one solve_ivp per piece [t0, t1] between consecutive knots
        edges = np.concatenate([[t_grid[0]], knot_times, [t_grid[-1]]])
        pred = np.empty((t_grid.size, self.state_dim), dtype=float)
        state = y_0.copy()
        for p, (t0, t1) in enumerate(zip(edges[:-1], edges[1:])):
            if p > 0:
                state = state.copy()
                state[self.jump_state_idx] += knot_amounts[p - 1]
            mask = (t_grid > t0) & (t_grid <= t1)
            if p == 0:
                mask |= np.isclose(t_grid, t0)
            t_eval = np.unique(np.concatenate([t_grid[mask], [t1]]))  # always carry the end state
            predicted_trajectory = solve_ivp(
                fun=self.nn_prediction,
                t_span=(t0, t1),
                y0=state,
                t_eval=t_eval,
                method=method,
                rtol=rtol,
                atol=atol,
                max_step=max_step,
                args=(Ws, bs)
            )

            if not predicted_trajectory.success:
                raise RuntimeError("solve_ivp failed: " f"status={predicted_trajectory.status}, message={predicted_trajectory.message}")

            for i in np.flatnonzero(mask):
                pred[i] = predicted_trajectory.y[:, np.flatnonzero(np.isclose(predicted_trajectory.t, t_grid[i]))[0]]
            state = predicted_trajectory.y[:, -1]

        return pred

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
        KNOTTING: the forward prediction of a trajectory is piecewise, using its own knots.

        Args:
            trajs: list of trajectory dictionaries (train or test set), KNOTTING: as returned by
              knotting.build_knotted_trajectories(). The entries read are
                'obs_times': (num_obs,) strictly increasing observation times, num_obs >= 2
                'Y_obs':     (num_obs, state_dim) the states observed at those times
                'phases':    KNOTTING: the trajectory's phases; every phase after the first starts at a state jump
                             (its 't0') of amount 'jump', added to state jump_state_idx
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
            # KNOTTING: the knots are the starts of the trajectory's phases after the first
            knot_times = [ph['t0'] for ph in tr['phases'][1:]]
            knot_amounts = [ph['jump'] for ph in tr['phases'][1:]]
            try:
                pred = self.get_predicted_trajectory(Y_obs[0], t_obs, knot_times, knot_amounts, method, rtol, atol, max_step)
            except RuntimeError:
                return nan_out
            per_traj.append(np.mean((pred - Y_obs) ** 2))
        per_traj = np.asarray(per_traj, dtype=float)
        mean, std = float(per_traj.mean()), float(per_traj.std())
        if return_range:
            return mean, std, float(per_traj.min()), float(per_traj.max())
        return mean, std
