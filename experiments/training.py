"""
Core training script: trains a single neural ODE model on a given set of trajectories and returns its results.

    settings = default_settings(benchmark) # then change any entry
    result = run_training(method, train_trajs, test_trajs, settings)

method chooses the model:
    'mono'          monolithic collocation model (node_pyomo_mono.py): one polynomial per trajectory
    'knotted_mono'  monolithic collocation model with a knot at every known state jump (node_pyomo_mono_knotting.py):
                    a hard constraint, or a penalty in the objective (settings 'knot_type', 'knot_penalty_param')
    'admm'          ADMM consensus collocation model (admm.py)
    'seq'           sequential neural ODE baseline (node_torch_multitraj.py)

The data arrive in complete form: train_trajs and test_trajs are lists of trajectory dicts as a benchmark's loader
returns them (see benchmarks.py), known state jumps included. This script prepares them for the chosen model, builds
it, trains it, scores it on both sets by forward rollout of the trained network, and returns one result dict in the
same format for every method.

It does not read files, choose train/test splits or seeds, loop over settings, or write results: that is the job of
the scripts that call it.
"""
import copy
import os
import time

import numpy as np

from src.models.simultaneous.knotting import build_knotted_trajectories, num_colloc_nodes, summarise_phases
from src.models.simultaneous.node_pyomo_mono import NODEPyomo
from src.models.simultaneous.node_pyomo_mono_knotting import KnottedNODEPyomo

METHODS = ('mono', 'knotted_mono', 'admm', 'seq')
METHOD_LABELS = {
    'mono': "monolithic",
    'knotted_mono': "knotted monolithic",
    'admm': "ADMM consensus",
    'seq': "sequential (torchdiffeq)",
}

def default_settings(benchmark) -> dict:
    """Every setting run_training() reads, with its default. benchmark (see benchmarks.py) supplies the defaults
    that depend on the data: state dimension, state bounds, jump state and node rule."""
    state_dim = len(benchmark.state_vars)
    return {
        # ---- shared by every method ----
        'layer_sizes': [state_dim, 16, state_dim],
        'model_init_seed': 0,          # seeds the initial network weights
        'l2_reg_param': 1e-3,          # L2 regularisation weight on the network parameters (collocation models)
        'jump_state_idx': benchmark.jump_state_idx,  # the state a known state jump is added to
        # rollout used to score a trained network; max_step None -> the smallest observation spacing of the first training trajectory
        'eval_opts': {'rtol': 1e-7, 'atol': 1e-9, 'max_step': None},

        # ---- collocation models ('mono', 'knotted_mono', 'admm') ----
        'param_bound': 10.0,           # box bound |theta| <= param_bound on every network parameter
        'state_bounds': tuple(benchmark.state_bounds),
        'transcription_method': 'dc',  # 'dc' | 'irrdc' (DC + integrated-residual penalty)
        'irrdc_param': None,           # IRR-DC: residual penalty weight mu
        'num_res_eval_nodes': None,    # IRR-DC: residual-evaluation nodes (per trajectory, or per phase for 'knotted_mono')
        # node rule (knotting.num_colloc_nodes): a phase of length dtau gets min_colloc_nodes + ceil(colloc_node_density * dtau)
        # nodes. 'knotted_mono' applies it to every phase; 'mono' and 'admm' to the whole time span, unless num_colloc_nodes is set.
        'min_colloc_nodes': benchmark.min_colloc_nodes,
        'colloc_node_density': benchmark.colloc_node_density,
        'num_colloc_nodes': None,      # 'mono', 'admm': nodes per trajectory; None -> the node rule
        'resample_obs': False,         # 'mono', 'admm': True -> cubic-spline resample the observations onto the nodes (one node per observation unless num_colloc_nodes is set)
        # 'knotted_mono': how the knot condition x+ = x- + a e_jump at every known state jump enters the NLP
        'knot_type': 'constraint',     # 'constraint' (hard knot: an equality constraint) | 'penalty' (soft knot: no constraint, a penalty in the objective)
        'knot_penalty_param': 0.1,     # knot_type 'penalty': the objective gains knot_penalty_param * sum_knots ||x+ - x- - a e_jump||^2
        # IPOPT options of the monolithic solves ('mono', 'knotted_mono')
        'ipopt_options': {'max_iter': 3000, 'tol': 1e-8, 'acceptable_tol': 1e-7, 'acceptable_iter': 15, 'print_level': 5},

        # ---- 'admm' only ----
        'admm': {
            'consensus_aggregator': 'relaxed',  # 'mean' | 'relaxed'
            'relaxation_alpha': 1.5,            # relaxation weight alpha
            'relaxation_start_iter': 25,        # iteration after which relaxed aggregation activates
            'sub_nlp_warmstart': 'consensus',   # 'consensus' | 'relaxed' | 'previous'
            'warmstart_start_iter': 25,         # iteration after which the sub-NLP warm start activates
            'adaptive_admm_penalty': False,     # adaptive rho via residual balancing
            'admm_penalty_init': 1.0,           # initial rho
            'adaptive_admm_penalty_mu': 3,      # adaptive-rho residual balancing factor
            'rho_max': 50,                      # upper clamp on the adaptive rho
            'adaptive_admm_tol': True,
            'trajs_per_block': 1,               # S: trajectories stitched into each ADMM block
            'num_blocks': None,                 # B: if set, overrides ceil(T / trajs_per_block)
            'admm_warm_init': False,            # True -> first-trajectory warmup solve; False -> cold seeded init per worker
            'use_pool': True,                   # solve the blocks in parallel worker processes
            'max_admm_iterations': 2000,
            'training_clock_budget': 60,        # wall-clock cap in minutes; None -> no cap
            'admm_abs_tol': 5e-4,
            'admm_rel_tol': 1e-3,
            'num_early_iterations': 5,          # opening iterations that use early_solver_options
            'num_convergence_confirmations': 3,
            'near_stopping_band': 1.0,
            'mse_eval_every': 10,               # record the prediction MSE every this many ADMM iterations
            # softer tolerances for the opening iterations (the blocks are far from consensus: tight solves are wasted)
            'early_solver_options': {'max_iter': 50, 'tol': 1e-4, 'acceptable_tol': 1e-3, 'print_level': 0},
            'late_solver_options': {'max_iter': 3000, 'tol': 1e-6, 'acceptable_tol': 1e-5, 'mu_init': 0.1, 'print_level': 0},
            'print_hyperparams': False,         # print the table of every ADMM hyperparameter before training
        },

        # ---- 'seq' only ----
        'seq': {
            'use_jumps': False,           # True -> restart the solver at each known state jump (training and rollout)
            'num_epochs': 20000,
            'mini_batch_size': None,      # None -> full batch over all training trajectories
            'lambda_reg': 1e-4,
            'learning_rate': 1e-4,
            'pretrain_iterations': 0,     # > 0 enables supervised derivative pre-training
            'pretrain_fraction': 0.2,
            'record_mse_every': 10,
            'time_budget_min': 60,        # wall-clock cap in minutes; None -> no cap
            'solver_method': 'dopri5',
            'rtol': 1e-3, 'atol': 1e-6, 'max_step': None,
            'eval_rtol': 1e-3, 'eval_atol': 1e-6,
            'device': 'cpu',
            'verbose': True,
            'log_every': 50,
        },
    }

def run_training(method: str, train_trajs: list[dict], test_trajs: list[dict], settings: dict) -> dict:
    """
    Train one model and score it.

    Args:
        method: 'mono' | 'knotted_mono' | 'admm' | 'seq'
        train_trajs, test_trajs: lists of trajectory dicts from a benchmark's loader, each with 'obs_times' (n,),
            'Y_obs' (n, D), 'feed_times' (K,) and 'feed_amounts' (K,) (the known state jumps; empty if none)
        settings: see default_settings()

    Returns:
        dict, JSON-serialisable, with the same entries for every method (None where one does not apply):
            'method', 'label'
            'jumps_in_rollout':  whether the known state jumps were applied when scoring (and so should be when plotting)
            'num_nodes_total', 'num_phases':  size of the collocation grid
            'knot_gap_rms':      'knotted_mono': RMS over knots and states of x+ - x- - a e_jump in the solution (zero for
                                 hard knots; the remaining gaps of soft knots). None if the data have no state jump.
            'build_time_s', 'train_runtime_s'
            'solve_info':        IPOPT status of a monolithic solve
            'final_mses':        {'train', 'train_std', 'train_min', 'train_max', 'test', 'test_std', 'test_min', 'test_max'}:
                                 mean and spread over trajectories of the per-trajectory rollout MSE
            'mse_history', 'residual_history', 'objective_history', 'block_sizes':  iteration histories ('admm', 'seq')
            'eval_opts':         the rollout options used to score
            'trained_params':    {'Ws', 'bs'}: the trained network, as nested lists
    """
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}; got {method!r}.")
    if not train_trajs or not test_trajs:
        raise ValueError("train_trajs and test_trajs must not be empty.")
    s = copy.deepcopy(settings)
    if s['transcription_method'] not in ('dc', 'irrdc'):
        raise ValueError(f"transcription_method must be 'dc' or 'irrdc'; got {s['transcription_method']!r}.")
    if s['transcription_method'] == 'irrdc' and method != 'seq' and (s['irrdc_param'] is None or s['num_res_eval_nodes'] is None):
        raise ValueError("transcription_method='irrdc' requires both irrdc_param and num_res_eval_nodes.")
    if s['knot_type'] not in ('constraint', 'penalty'):
        raise ValueError(f"knot_type must be 'constraint' or 'penalty'; got {s['knot_type']!r}.")
    if method == 'knotted_mono' and s['knot_type'] == 'penalty' and not (s['knot_penalty_param'] is not None and s['knot_penalty_param'] > 0):
        raise ValueError(f"knot_type='penalty' requires knot_penalty_param > 0; got {s['knot_penalty_param']!r}.")
    if s['eval_opts'].get('max_step') is None:
        s['eval_opts']['max_step'] = float(np.min(np.diff(train_trajs[0]['obs_times'])))
    end_time = float(max(tr['obs_times'][-1] for tr in train_trajs))  # time span [0, end_time], shared by every trajectory

    print(f"\n{'=' * 80}\nTraining {METHOD_LABELS[method]} model: {len(train_trajs)} train / {len(test_trajs)} test trajectories, "
          f"network {s['layer_sizes']}\n{'=' * 80}")
    result = {
        'method': method, 'label': METHOD_LABELS[method], 'jumps_in_rollout': False,
        'num_nodes_total': None, 'num_phases': None, 'knot_gap_rms': None, 'build_time_s': None, 'train_runtime_s': None, 'solve_info': None,
        'final_mses': None, 'mse_history': None, 'residual_history': None, 'objective_history': None, 'block_sizes': None,
        'eval_opts': s['eval_opts'], 'trained_params': None,
    }
    trainer = {'mono': _train_mono, 'knotted_mono': _train_knotted_mono, 'admm': _train_admm, 'seq': _train_seq}[method]
    result.update(trainer(train_trajs, test_trajs, end_time, s))
    result['omp_num_threads'] = os.environ.get("OMP_NUM_THREADS")  # as used by the IPOPT solves (set by solve_model if unset)
    mses = result['final_mses']
    print(f"{METHOD_LABELS[method]}: train {result['train_runtime_s']:.1f} s | train MSE {mses['train']:.3e} | test MSE {mses['test']:.3e}")
    return result

# ------------------------------ helpers ------------------------------- #

def _collocation_args(s: dict) -> dict:
    """Constructor arguments that the collocation models share."""
    return dict(
        layer_sizes=s['layer_sizes'],
        state_lower_bound=s['state_bounds'][0], state_upper_bound=s['state_bounds'][1],
        param_lower_bound=-s['param_bound'], param_upper_bound=s['param_bound'],
        l2_reg_param=s['l2_reg_param'], seed=s['model_init_seed'],
        transcription_method=s['transcription_method'], irrdc_param=s['irrdc_param'],
        num_res_eval_nodes=s['num_res_eval_nodes'],
    )

def _nodes_per_traj(end_time: float, s: dict):
    """Collocation nodes per trajectory of the models with one polynomial per trajectory ('mono', 'admm')."""
    if s['num_colloc_nodes'] is not None or s['resample_obs']:
        return s['num_colloc_nodes']  # None with resample_obs: the model uses one node per observation
    return num_colloc_nodes(end_time, s['min_colloc_nodes'], s['colloc_node_density'])  # the whole time span is one phase

def _without_jumps(trajs: list[dict]) -> list[dict]:
    """The trajectories as the models that ignore jumps take them: observations only."""
    return [{'obs_times': tr['obs_times'], 'Y_obs': tr['Y_obs']} for tr in trajs]

def _stack(trajs: list[dict], what: str):
    """(t_grid (N,), Y (T, N, D)) for the models that need every trajectory on one observation grid."""
    t_grid = np.asarray(trajs[0]['obs_times'], dtype=float)
    if any(len(tr['obs_times']) != len(t_grid) or not np.allclose(tr['obs_times'], t_grid) for tr in trajs):
        raise ValueError(f"{what}: all trajectories must share one observation time grid.")
    return t_grid, np.stack([np.asarray(tr['Y_obs'], dtype=float) for tr in trajs])

def _mses(train, test) -> dict:
    """final_mses entry from two (mean, std, min, max) tuples; entries may be None."""
    as_float = lambda v: None if v is None else float(v)
    keys = ('', '_std', '_min', '_max')
    return {**{f"train{k}": as_float(v) for k, v in zip(keys, train)}, **{f"test{k}": as_float(v) for k, v in zip(keys, test)}}

def _params(Ws, bs) -> dict:
    return {"Ws": [np.asarray(W, dtype=float).tolist() for W in Ws], "bs": [np.asarray(b, dtype=float).tolist() for b in bs]}

def print_admm_hyperparams(admm_config: dict, admm_training_options: dict) -> None:
    """Print a table of EVERY ADMM hyperparameter. Generic on purpose: it dumps every key of the two dicts (minus
    the bulky data arrays), so it cannot drift out of sync when a hyperparameter is renamed or added."""
    skip = {"trajs", "Y_obs", "obs_times", "mse_eval_options"}
    rows = [(k, v) for k, v in admm_training_options.items() if k not in skip]
    mse_opts = admm_training_options.get("mse_eval_options", {})
    rows += [(f"mse_eval_{k}", mse_opts[k]) for k in ("rtol", "atol", "max_step") if k in mse_opts]
    rows += [(k, v) for k, v in admm_config.items() if k not in skip]
    width = max(len(k) for k, _ in rows)
    bar = "=" * 64
    print(f"\n{bar}\nADMM HYPERPARAMETERS\n{bar}")
    for k, v in rows:
        print(f"  {k:<{width}} : {v}")
    print(f"{bar}\n")

# ------------------------------ one function per method ------------------------------- #

def _solve_and_score(model, train_eval, test_eval, s: dict, build_s: float) -> dict:
    """Solve a monolithic model and score it on both sets."""
    t0 = time.perf_counter()
    info = model.solve_model(s['ipopt_options'])
    solve_s = time.perf_counter() - t0
    return {
        'num_nodes_total': int(model.total_colloc_nodes), 'build_time_s': build_s, 'train_runtime_s': solve_s,
        'solve_info': info,
        'final_mses': _mses(model.compute_prediction_mse(train_eval, return_range=True, **s['eval_opts']),
                            model.compute_prediction_mse(test_eval, return_range=True, **s['eval_opts'])),
        'trained_params': _params(model.convert_weights(), model.convert_biases()),
    }

def _train_mono(train_trajs, test_trajs, end_time, s) -> dict:
    nodes = _nodes_per_traj(end_time, s)
    print(f"One polynomial per trajectory, {'one node per observation' if nodes is None else f'{nodes} nodes each'}; "
          f"known state jumps are not modelled.")
    t0 = time.perf_counter()
    model = NODEPyomo(_without_jumps(train_trajs), end_time=end_time, resample_obs=s['resample_obs'], num_colloc_nodes=nodes,
                      **_collocation_args(s))
    out = _solve_and_score(model, _without_jumps(train_trajs), _without_jumps(test_trajs), s, time.perf_counter() - t0)
    return {**out, 'num_phases': len(train_trajs)}

def _train_knotted_mono(train_trajs, test_trajs, end_time, s) -> dict:
    # phases of every training trajectory and the collocation nodes of each: the input of the knotted model
    knotted_trajs = build_knotted_trajectories(train_trajs, s['min_colloc_nodes'], s['colloc_node_density'], end_time=end_time)
    nodes_per_phase = [ph['num_colloc_nodes'] for tr in knotted_trajs for ph in tr['phases']]
    print(summarise_phases(knotted_trajs))
    print(f"{len(nodes_per_phase)} phases, {sum(nodes_per_phase)} nodes ({min(nodes_per_phase)} to {max(nodes_per_phase)} per phase); "
          + ("a hard knot (equality constraint) at every known state jump." if s['knot_type'] == 'constraint' else
             f"a soft knot (penalty, weight {s['knot_penalty_param']:g}) at every known state jump."))
    t0 = time.perf_counter()
    model = KnottedNODEPyomo(knotted_trajs, jump_state_idx=s['jump_state_idx'], knot_type=s['knot_type'],
                             knot_penalty_param=s['knot_penalty_param'], **_collocation_args(s))
    # the test set in the form the knotted model reads (its node counts are not used)
    knotted_test_trajs = build_knotted_trajectories(test_trajs, s['min_colloc_nodes'], s['colloc_node_density'])
    out = _solve_and_score(model, knotted_trajs, knotted_test_trajs, s, time.perf_counter() - t0)
    gaps = model.get_knot_gaps()  # x+ - x- - a e_jump at every knot of the solution
    knot_gap_rms = float(np.sqrt(np.mean(gaps ** 2))) if gaps.size else None
    if knot_gap_rms is not None:
        print(f"Knot gaps of the solution ({s['knot_type']}): RMS {knot_gap_rms:.3e}, max {np.abs(gaps).max():.3e} over {len(gaps)} knots.")
    return {**out, 'num_phases': int(model.num_phases), 'knot_gap_rms': knot_gap_rms, 'jumps_in_rollout': True}

def _train_admm(train_trajs, test_trajs, end_time, s) -> dict:
    from src.models.simultaneous.admm import ADMM  # imported here: only this method needs the worker pool
    a = s['admm']
    multi_traj_blocks = (a['num_blocks'] is not None and a['num_blocks'] < len(train_trajs)) or \
        (a['num_blocks'] is None and a['trajs_per_block'] > 1)
    if s['transcription_method'] == 'irrdc' and multi_traj_blocks:
        raise ValueError("transcription_method='irrdc' is only supported with one trajectory per ADMM block "
                         "(trajs_per_block=1 and no num_blocks).")
    # the ADMM class scores itself on arrays, so every trajectory must share one observation grid
    train_grid, Y_obs = _stack(train_trajs, "admm training set")
    test_grid, Y_test_obs = _stack(test_trajs, "admm test set")
    nodes = _nodes_per_traj(end_time, s)
    collocation_args = _collocation_args(s)
    admm_config = dict(
        trajs=_without_jumps(train_trajs),
        end_time=end_time,
        **collocation_args,  # seed: master seed -> per-worker cold-init child seeds
        use_pool=a['use_pool'],
        admm_warm_init=a['admm_warm_init'],
        adaptive_admm_penalty=a['adaptive_admm_penalty'],
        admm_penalty_init=a['admm_penalty_init'],
        adaptive_admm_penalty_mu=a['adaptive_admm_penalty_mu'],
        adaptive_admm_penalty_max=a['rho_max'],
        trajs_per_block=a['trajs_per_block'],
        num_blocks=a['num_blocks'],
        adaptive_admm_tol=a['adaptive_admm_tol'],
        resample_obs=s['resample_obs'],
        num_colloc_nodes=nodes,
        relaxation_alpha=a['relaxation_alpha'],
        relaxation_start_iter=a['relaxation_start_iter'],
        warmstart_start_iter=a['warmstart_start_iter'],
    )
    admm_training_options = dict(
        early_solver_options=a['early_solver_options'],
        late_solver_options=a['late_solver_options'],
        admm_abs_tol=a['admm_abs_tol'],
        admm_rel_tol=a['admm_rel_tol'],
        max_admm_iterations=a['max_admm_iterations'],
        num_early_iterations=a['num_early_iterations'],
        num_convergence_confirmations=a['num_convergence_confirmations'],
        near_stopping_band=a['near_stopping_band'],
        training_clock_budget=a['training_clock_budget'],
        consensus_aggregator=a['consensus_aggregator'],
        sub_nlp_warmstart=a['sub_nlp_warmstart'],
        mse_eval_options={"train_grid": train_grid, "Y_obs": Y_obs, "test_grid": test_grid, "Y_test_obs": Y_test_obs, **s['eval_opts']},
        mse_eval_every=a['mse_eval_every'],
    )
    if a['print_hyperparams']:
        print_admm_hyperparams(admm_config, admm_training_options)
    t0 = time.perf_counter()
    admm = ADMM(**admm_config)
    build_s = time.perf_counter() - t0
    admm.run_admm_training(**admm_training_options)
    return {
        'build_time_s': build_s, 'train_runtime_s': float(admm.train_runtime),
        'final_mses': _mses((admm.final_train_mse, None, None, None),
                            (admm.final_test_mse, admm.final_test_mse_std, *admm.final_test_mse_range)),
        'mse_history': admm.mse_history, 'residual_history': admm.residual_history, 'objective_history': admm.objective_history,
        'block_sizes': [len(idxs) for idxs in admm.block_traj_idxs],
        'trained_params': _params(admm.consensus_Ws, admm.consensus_bs),
    }

def _train_seq(train_trajs, test_trajs, end_time, s) -> dict:
    import torch  # imported here: only this method needs PyTorch
    from src.models.sequential.node_torch_multitraj import tensors_from_trajs, train_sequential_multitraj
    q = s['seq']
    Y_obs, train_grid, jumps = tensors_from_trajs(train_trajs)
    Y_test, test_grid, jumps_test = tensors_from_trajs(test_trajs)
    t0 = time.perf_counter()
    model, history = train_sequential_multitraj(
        Y_obs=Y_obs, t_grid=train_grid, layer_sizes=s['layer_sizes'],
        num_epochs=q['num_epochs'], mini_batch_size=q['mini_batch_size'], lambda_reg=q['lambda_reg'],
        learning_rate=q['learning_rate'], pretrain_iterations=q['pretrain_iterations'], pretrain_fraction=q['pretrain_fraction'],
        Y_obs_test=Y_test, test_grid=test_grid,
        jumps=jumps if q['use_jumps'] else None, jumps_test=jumps_test if q['use_jumps'] else None,
        jump_state_idx=s['jump_state_idx'],
        record_mse_every=q['record_mse_every'], time_budget_min=q['time_budget_min'], solver_method=q['solver_method'],
        rtol=q['rtol'], atol=q['atol'], max_step=q['max_step'], eval_rtol=q['eval_rtol'], eval_atol=q['eval_atol'],
        device=q['device'], seed=s['model_init_seed'], verbose=q['verbose'], log_every=q['log_every'],
    )
    with torch.no_grad():  # torch stores a layer's weight as (out, in); the collocation models as (in, out)
        Ws = [layer.weight.detach().cpu().numpy().T for layer in model.model.layers]
        bs = [layer.bias.detach().cpu().numpy()[None, :] for layer in model.model.layers]
    return {
        'train_runtime_s': time.perf_counter() - t0, 'jumps_in_rollout': bool(q['use_jumps']),
        # the sequential model records mean MSEs only (no per-trajectory spread)
        'final_mses': _mses((history['train_mse'][-1], None, None, None), (history['test_mse'][-1], None, None, None)),
        'mse_history': history,
        'trained_params': _params(Ws, bs),
    }
