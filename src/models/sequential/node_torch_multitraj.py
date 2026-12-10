'''
Multi-trajectory sequential Neural ODE training.

Extends the single-trajectory 'NODESequential' baseline to train ONE shared
vector field f_theta jointly across multiple independent trajectories.

All trajectories in a mini-batch are integrated together
with a single batched `odeint` call over one shared time grid (one shared
adaptive step schedule). This is the canonical approach on GPUs
and a simple baseline on a CPU.

Known state jumps (optional): if each trajectory comes with its jump times and
amounts ('jumps'), the solver is restarted at every jump time and the jump is
applied to the state in between (y+ = y- + a). This is the sequential
counterpart of the hard knots in node_pyomo_mono_knotting.py.
'''
import time
from itertools import chain, groupby
import numpy as np
import torch
from torch.optim import Adam
from torchdiffeq import odeint
from scipy.interpolate import CubicSpline
from .node_torch_base import FeedForwardNN

class NODESequentialMultiTraj():
    """
    Sequential Neural ODE training jointly on T trajectories sharing one f_theta.

    Y_obs holds the T trajectories, shape (T, N, state_dim); all trajectories share the
    time grid. Autonomous networks only (no exogeneous inputs).

    Loss is the summed per-trajectory MSE plus optional L2 regularisation, so
    'mini_batch_size = T' reproduces the all-trajectory objective.

    jumps (optional): one (times, amounts) pair per trajectory, the known times at which
    state 'jump_state_idx' jumps by the given amounts. The solver restarts at each of them
    (see _solve_with_restarts). None = no restarts: a single continuous flow.
    """
    def __init__(self,
        Y_obs: torch.Tensor,
        t_grid: torch.Tensor,
        layer_sizes: list[int],
        jumps: list = None,
        jump_state_idx: int = 0,
        lambda_reg: float = 0.0,
        solver_method: str = "dopri5",
        rtol: float = 1e-3,
        atol: float = 1e-6,
        max_step: float = None,
        device: str = "cpu"
    ) -> None:
        if Y_obs.ndim != 3:
            raise ValueError("Y_obs must be a 3D tensor of shape (T, N, state_dim).")
        if t_grid.ndim != 1:
            raise ValueError("t_grid must be a 1D tensor.")
        if t_grid.shape[0] != Y_obs.shape[1]:
            raise ValueError("t_grid length must match Y_obs time dimension (axis 1).")
        if torch.any(torch.diff(t_grid) <= 0):
            raise ValueError("t_grid must be strictly increasing.")

        self.device = torch.device(device)
        self.num_traj, self.N, self.state_dim = Y_obs.shape
        self.Y_obs = Y_obs.to(device=self.device, dtype=torch.float32)
        self.y0_all = self.Y_obs[:, 0, :].contiguous() # per-trajectory initial values - (T, D)

        if jumps is not None and len(jumps) != self.num_traj:
            raise ValueError(f"jumps needs one (times, amounts) pair per trajectory ({self.num_traj}); got {len(jumps)}.")
        if not 0 <= jump_state_idx < self.state_dim:
            raise ValueError(f"jump_state_idx must be in [0, {self.state_dim}); got {jump_state_idx}.")
        self.jumps = jumps
        self.jump_state_idx = jump_state_idx

        self.lambda_reg = lambda_reg
        self.solver_method = solver_method
        self.rtol = rtol
        self.atol = atol
        self.max_step = max_step
        self.t_grid = t_grid.to(device=self.device, dtype=torch.float32) # (N,)
        self.layer_sizes = layer_sizes

        if self.layer_sizes[0] != self.state_dim:
            raise ValueError(f"layer_sizes[0] must equal state_dim ({self.state_dim}).")
        if self.layer_sizes[-1] != self.state_dim:
            raise ValueError("layer_sizes[-1] must equal state_dim.")

        self.model = FeedForwardNN(self.layer_sizes).to(self.device)

    def ode_rhs(self, t: torch.Tensor, y0: torch.Tensor) -> torch.Tensor:
        """RHS f_theta(y, t) called by the IVP solver."""
        return self.model(y0)

    def forward_solve(self,
        y0: torch.Tensor = None,
        t_grid: torch.Tensor = None,
        rtol: float = None,
        atol: float = None,
        max_step: float = None,
        jumps: list = None
    ) -> torch.Tensor:
        """
        Integrate the Neural ODE from a batched y0 over t_grid.

        Defaults to the initial conditions of all T trajectories (self.y0_all, shape
        (T, D)) over self.t_grid, returning (T, N, D). Passing a subset (m, D)
        integrates that mini-batch -> (m, N, D). y0 is always 2D (m, D); a single
        trajectory is m = 1, so the output is uniformly (m, N, D).

        jumps: one (times, amounts) pair per trajectory in y0; the solver restarts at
        each jump time. Defaults to self.jumps for all T trajectories (y0 = None); with an
        explicit y0, pass that subset's jumps (None = no restarts).
        """
        if y0 is None and jumps is None:
            jumps = self.jumps
        y0_eval = self.y0_all if y0 is None else y0.to(device=self.device, dtype=torch.float32)
        if y0_eval.ndim != 2:
            raise ValueError("forward_solve expects a batched y0 of shape (m, D).")
        t_eval = self.t_grid if t_grid is None else t_grid.to(device=self.device, dtype=torch.float32)
        rtol = self.rtol if rtol is None else float(rtol)
        atol = self.atol if atol is None else float(atol)
        max_step = self.max_step if max_step is None else float(max_step)
        options = None if max_step is None else {"max_step": float(max_step)}

        solver_args = dict(method=self.solver_method, rtol=rtol, atol=atol, options=options)
        if jumps is None:
            Y = odeint(self.ode_rhs, y0_eval, t_eval, **solver_args)
        else:
            Y = self._solve_with_restarts(y0_eval, t_eval, jumps, solver_args)
        return Y.permute(1, 0, 2).contiguous() # changed to (m, N, D)

    def _solve_with_restarts(self,
        y0: torch.Tensor,
        t_eval: torch.Tensor,
        jumps: list,
        solver_args: dict
    ) -> torch.Tensor:
        """
        Integrate the batch y0 (m, D) over t_eval, restarting the solver at every jump time -> (N, m, D).

        jumps[i] = (times, amounts) of trajectory i. The jump times of all m trajectories are
        pooled: the whole batch is integrated from one jump time to the next, and at each one
        only the trajectory it belongs to has its amount added to state jump_state_idx
        (y+ = y- + a). The other trajectories are restarted there too, with an unchanged state.

        A state at exactly a jump time is the pre-jump value. Jumps outside
        [t_eval[0], t_eval[-1]) are ignored. Autograd flows through the restarts.
        """
        if len(jumps) != y0.shape[0]:
            raise ValueError(f"jumps needs one (times, amounts) pair per trajectory ({y0.shape[0]}); got {len(jumps)}.")
        t_np = t_eval.detach().cpu().numpy()  # jump times are cast to this dtype, so they compare as the solver sees them
        events = sorted(  # (time, trajectory, amount) over the whole batch
            (tau, i, a)
            for i, (times, amounts) in enumerate(jumps)
            for tau, a in zip(np.asarray(times, dtype=t_np.dtype).ravel(), np.asarray(amounts, dtype=float).ravel(),
                              strict=True)
            if t_np[0] <= tau < t_np[-1]
        )

        Y = [y0.unsqueeze(0)]  # the state at t_eval[0]
        y, t_start, n_done = y0, t_np[0], 1  # n_done: observation times filled so far
        # one pass per distinct jump time, then a last one (with no jump) to the end of t_eval
        for tau, group in chain(groupby(events, key=lambda e: e[0]), [(t_np[-1], ())]):
            if tau > t_start:
                n_seg = np.searchsorted(t_np, tau, side="right") - n_done  # observation times in (t_start, tau]
                t_seg = np.concatenate([[t_start], t_np[n_done:n_done + n_seg]])
                if t_seg[-1] < tau:
                    t_seg = np.append(t_seg, tau)
                sol = odeint(self.ode_rhs, y, torch.as_tensor(t_seg, device=self.device), **solver_args)
                Y.append(sol[1:1 + n_seg])
                y, t_start, n_done = sol[-1], tau, n_done + n_seg
            jump = torch.zeros_like(y)
            for _, i, a in group:
                jump[i, self.jump_state_idx] += a
            y = y + jump
        return torch.cat(Y, dim=0)

    def compute_loss(self, Y: torch.Tensor, Y_obs: torch.Tensor = None) -> torch.Tensor:
        """
        Summed per-trajectory MSE + L2 reg.

        Y and Y_obs are (m, N, D). Defaults to all trajectories (m = T).
        """
        target = self.Y_obs if Y_obs is None else Y_obs
        mse = (Y - target).pow(2).sum() / self.N
        if self.lambda_reg <= 0.0:
            return mse
        l2 = sum(p.pow(2).sum() for p in self.model.parameters())
        return mse + self.lambda_reg * l2

    def pretrain(self,
        num_iterations: int,
        Y_obs: torch.Tensor = None,
        learning_rate: float = 1e-3,
        fraction: float = 0.2,
        verbose: bool = False,
        log_every: int = 100
    ) -> list[float]:
        """
        Supervised pre-training on numerically estimated state derivatives.
        
        Uses a cubic spline fitted to the first 'fraction' of training observations
        to estimate dY/dt and trains f_theta as a regression model directly on those
        targets. This places the network in a reasonable region before the more
        expensive solver-in-the-loop phase.

        Not jump-aware: the spline is fitted straight through any jump in the
        pre-training window, which distorts the derivative targets around it.
        """
        n_pre = max(2, int(self.N * fraction))
        t_pre = self.t_grid[:n_pre] # (n_pre,)
        Y_pre = self.Y_obs[:, :n_pre, :] if Y_obs is None else Y_obs[:, :n_pre, :] 

        t_pre_np = t_pre.detach().cpu().numpy()
        Y_pre_np = Y_pre.detach().cpu().numpy()
        spline = CubicSpline(t_pre_np, Y_pre_np, axis=1)
        dY_target_np = spline(t_pre_np, 1).astype(np.float32) # first derivative 

        dY_target = torch.tensor(dY_target_np, device=self.device, dtype=torch.float32)  # (m, n_pre, state_dim)

        optimizer = Adam(self.model.parameters(), lr=learning_rate)
        loss_history: list[float] = []

        self.model.train() # set NN to training mode 
        for iteration in range(num_iterations):
            optimizer.zero_grad() # clear grads from prev step
            dY_pred = self.model(Y_pre) # (m, n_pre, state_dim)
            loss_val = (dY_pred - dY_target).pow(2).mean()
            loss_val.backward() # backprop
            optimizer.step() # update params

            loss_scalar = float(loss_val.detach().cpu())
            loss_history.append(loss_scalar)
            if verbose and (iteration + 1) % max(1, log_every) == 0:
                print(f"  [pretrain] iter {iteration + 1}/{num_iterations}: loss={loss_scalar:.6f}")

        return loss_history

    def compute_prediction_mse(self,
            Y_obs: torch.Tensor,
            t_grid: torch.Tensor,
            rtol: float = None,
            atol: float = None,
            max_step: float = None,
            jumps: list = None
    ) -> tuple[float, float]:
        """
        MSE between observed and predicted trajectories with the current parameters.
        Per-trajectory mean, then the mean and (population) std across trajectories.
        jumps: the known jumps of the trajectories in Y_obs (None = no restarts).

        Returns (nan, nan) if the field is unstable (solver raises), so unstable
        early-training points are skipped rather than crashing the run.
        """
        Y_ref = self.Y_obs if Y_obs is None else Y_obs.to(device=self.device, dtype=torch.float32) # (m, N, D)

        self.model.eval()
        try:
            with torch.no_grad():
                Y_pred = self.forward_solve(y0=Y_ref[:, 0, :], t_grid=t_grid, rtol=rtol, atol=atol, max_step=max_step,
                                            jumps=jumps)  # (m, N, D)
        except (RuntimeError, AssertionError):
            return float("nan"), float("nan")
        finally:
            self.model.train()
        mse = (Y_pred - Y_ref).pow(2).mean(dim=(1, 2)) # (m,)

        return float(mse.mean()), float(mse.std(unbiased=False)) # unbiased=False to match numpy's np.std (population) used by ADMM.

    def train(self,
        num_epochs: int,
        learning_rate: float = 1e-3,
        mini_batch_size: int = None,
        pretrain_iterations: int = 0,
        pretrain_fraction: float = 0.2,
        Y_obs_test: torch.Tensor = None,
        test_grid: torch.Tensor = None,
        jumps_test: list = None,
        record_mse_every: int = 3,
        time_budget_min: float = None,
        eval_rtol: float = 1e-3,
        eval_atol: float = 1e-6,
        seed: int = None,
        verbose: bool = False,
        log_every: int = 50
    ) -> dict[str, list[float]]:
        """
        Train via mini-batch Adam solver-in-the-loop backpropagation.

        Args:
        - num_epochs: passes over all T trajectories.
        - learning_rate: Adam learning rate (default 1e-3, per JPC Appendix A.2).
        - mini_batch_size: trajectories per Adam step; None or >= T => full batch.
        - pretrain_iterations / pretrain_fraction: optional supervised
          derivative pre-training across trajectories (0 = disabled).
        - Y_obs_test (T_test, N_test, D), test_grid (N_test,): optional held-out
          trajectories for the test-MSE history.
        - jumps_test: the known jumps of the test trajectories, one (times, amounts)
          pair each (only needed if the model was built with jumps).
        - record_mse_every: record train/test MSE every this many OPTIMISER UPDATES
          (mini-batch steps), not epochs. 1 = record after every update.
        - time_budget_min: if set, stop once training wall-clock exceeds this.
        - eval_rtol / eval_atol: tolerances for the MSE-evaluation forward solves;
          set these to match the tolerances used to evaluate the ADMM model.
        - seed: seeds mini-batch shuffling for reproducibility.

        Returns 'mse_history' with keys time_min, train_mse, train_mse_std,
        test_mse, test_mse_std. 'time_min' measures wall-clock training time, with 
        the timer paused during MSE evaluation.
        """
        if num_epochs <= 0:
            raise ValueError("num_epochs must be positive.")
        generator = None
        if seed is not None:
            generator = torch.Generator().manual_seed(int(seed))

        if pretrain_iterations > 0:
            if verbose:
                print(
                    f"Pre-training for {pretrain_iterations} iterations on first "
                    f"{pretrain_fraction * 100:.0f}% of each trajectory ..."
                )
            self.pretrain(
                num_iterations=pretrain_iterations,
                learning_rate=learning_rate,
                fraction=pretrain_fraction,
                verbose=verbose,
                log_every=log_every
            )

        m = self.num_traj if mini_batch_size is None else max(1, mini_batch_size)
        if Y_obs_test is not None and test_grid is not None:
            Y_test = Y_obs_test.to(device=self.device, dtype=torch.float32)
            t_test = test_grid.to(device=self.device, dtype=torch.float32)
        mse_history = {
            "time_min": [], "train_mse": [], "train_mse_std": [],
            "test_mse": [], "test_mse_std": [],
        }

        optimizer = Adam(self.model.parameters(), lr=learning_rate) 
        self.model.train()
        t_start = time.perf_counter()

        def mse_record():
            # Record wall-clock convergence (prediction MSE) using the current model
            # Timer is paused for evaluation
            nonlocal t_start
            t_eval0 = time.perf_counter()
            train_mse, train_mse_std = self.compute_prediction_mse(
                self.Y_obs, self.t_grid, rtol=eval_rtol, atol=eval_atol, jumps=self.jumps
            )
            if Y_obs_test is not None and test_grid is not None:
                test_mse, test_mse_std = self.compute_prediction_mse(
                    Y_test, t_test, rtol=eval_rtol, atol=eval_atol, jumps=jumps_test
                )
            else:
                test_mse, test_mse_std = float("nan"), float("nan")
            elapsed_min = (time.perf_counter() - t_start) / 60.0
            mse_history["time_min"].append(elapsed_min)
            mse_history["train_mse"].append(train_mse)
            mse_history["train_mse_std"].append(train_mse_std)
            mse_history["test_mse"].append(test_mse)
            mse_history["test_mse_std"].append(test_mse_std)
            t_start += time.perf_counter() - t_eval0  # exclude eval cost from timer

        # training loop
        update = 0
        mse_record() # initial (post-pretrain) point
        stop = False
        for epoch in range(num_epochs):
            perm = torch.randperm(self.num_traj, generator=generator).to(self.device)
            for start in range(0, self.num_traj, m):
                batch_idxs = perm[start:start + m]
                optimizer.zero_grad()
                batch_jumps = None if self.jumps is None else [self.jumps[i] for i in batch_idxs.tolist()]
                Y = self.forward_solve(y0=self.y0_all[batch_idxs], jumps=batch_jumps) # (m, N, D)
                loss_val = self.compute_loss(Y, self.Y_obs[batch_idxs, :, :]) 
                loss_val.backward()
                optimizer.step()
                update += 1
                if update % max(1, record_mse_every) == 0:
                    mse_record()
                if verbose and update % max(1, log_every) == 0:
                    print(f"[seq-multitraj] epoch {epoch + 1} update {update}: "
                          f"loss={float(loss_val.detach().cpu()):.6e}")
                if time_budget_min is not None and (time.perf_counter() - t_start) / 60.0 >= time_budget_min:
                    stop = True
                    break
            if stop:
                break

        if not mse_history["time_min"] or update % max(1, record_mse_every) != 0:
            mse_record()  # ensure the final state is recorded

        return mse_history

    def get_predicted_trajectory(self,
            y0: torch.Tensor,
            t_grid: torch.Tensor = None,
            rtol: float = None,
            atol: float = None,
            max_step: float = None,
            jumps: list = None
    ) -> torch.Tensor:
        """
        Integrate the trained model from a batch of initial conditions y0 (m, D)
        over t_grid, returning (m, N, D). A single (D,) state is promoted to
        (1, D), so a single trajectory comes back as (1, N, D).
        jumps: the known jumps to apply, one (times, amounts) pair per trajectory in y0.

        Optional rtol/atol/max_step args override the construction-time tolerances.
        """
        y0 = y0.to(device=self.device, dtype=torch.float32)
        if y0.ndim == 1:
            y0 = y0.unsqueeze(0)  # (D,) -> (1, D)
        self.model.eval()
        with torch.no_grad():
            Y = self.forward_solve(
                y0=y0,
                t_grid=t_grid if t_grid is not None else self.t_grid,
                rtol=rtol, atol=atol, max_step=max_step, jumps=jumps
            )
        return Y


def tensors_from_trajs(trajs: list[dict]) -> tuple[torch.Tensor, torch.Tensor, list]:
    """
    Convert the trajectory dicts of vdpo_loader.load_vdpo_trajectories() or
    fedbatch_loader.load_feed_trajectories() into the
    inputs of the sequential model:
        Y_obs (T, N, D), t_grid (N,), jumps = one (feed_times, feed_amounts) pair per trajectory.
    The loader has already split the CSV into observation rows and feed rows. All trajectories
    must share their observation times.
    """
    t_grid = trajs[0]['obs_times']
    if any(len(tr['obs_times']) != len(t_grid) or not np.allclose(tr['obs_times'], t_grid) for tr in trajs):
        raise ValueError("All trajectories must share one observation time grid.")
    Y_obs = torch.tensor(np.stack([tr['Y_obs'] for tr in trajs]), dtype=torch.float32)
    jumps = [(tr['feed_times'], tr['feed_amounts']) for tr in trajs]
    return Y_obs, torch.tensor(t_grid, dtype=torch.float32), jumps


def train_sequential_multitraj(
    Y_obs: torch.Tensor,
    t_grid: torch.Tensor,
    layer_sizes: list[int],
    num_epochs: int,
    mini_batch_size: int = None,
    lambda_reg: float = 0.0,
    learning_rate: float = 1e-3,
    pretrain_iterations: int = 0,
    pretrain_fraction: float = 0.2,
    Y_obs_test: torch.Tensor = None,
    test_grid: torch.Tensor = None,
    jumps: list = None,
    jumps_test: list = None,
    jump_state_idx: int = 0,
    record_mse_every: int = 3,
    time_budget_min: float = None,
    solver_method: str = "dopri5",
    rtol: float = 1e-3,
    atol: float = 1e-6,
    max_step: float = None,
    eval_rtol: float = 1e-3,
    eval_atol: float = 1e-6,
    device: str = "cpu",
    seed: int = None,
    verbose: bool = False,
    log_every: int = 100
) -> tuple["NODESequentialMultiTraj", dict[str, list[float]]]:
    """
    Build and train a sequential Neural ODE jointly on multiple trajectories.

    Y_obs has shape (T, N, state_dim). Set mini_batch_size to T (or None) for
    full-batch Adam optimization. Returns (model, mse_history).

    jumps / jumps_test: known state jumps of the train / test trajectories, one
    (times, amounts) pair per trajectory, applied to state jump_state_idx with a
    solver restart at each jump time. None = no restarts.
    """
    if seed is not None:
        # seed before constructing the network so weight init is reproducible too
        torch.manual_seed(seed)
        np.random.seed(seed)

    model = NODESequentialMultiTraj(
        Y_obs=Y_obs,
        t_grid=t_grid,
        layer_sizes=layer_sizes,
        jumps=jumps,
        jump_state_idx=jump_state_idx,
        lambda_reg=lambda_reg,
        solver_method=solver_method,
        rtol=rtol,
        atol=atol,
        max_step=max_step,
        device=device
    )
    mse_history = model.train(
        num_epochs=num_epochs,
        learning_rate=learning_rate,
        mini_batch_size=mini_batch_size,
        pretrain_iterations=pretrain_iterations,
        pretrain_fraction=pretrain_fraction,
        Y_obs_test=Y_obs_test,
        test_grid=test_grid,
        jumps_test=jumps_test,
        record_mse_every=record_mse_every,
        time_budget_min=time_budget_min,
        eval_rtol=eval_rtol,
        eval_atol=eval_atol,
        seed=seed,
        verbose=verbose,
        log_every=log_every
    )

    return model, mse_history
