"""
Script to run a training-set-size (T) scaling sweep and extract per-T training metrics.

Over multiple runs (diff. seeds), sweeps the number of training trajectories T (with a fixed test set)
and, for each T, trains the enabled Neural-ODE models on the same split, one call of the core
(training.run_training) per model:
-- monolithic collocation model (Pyomo/IPOPT, block-diagonal DC or IRR-DC) -> 'mono'
-- ADMM consensus collocation model (Pyomo/IPOPT, DC or IRR-DC)            -> 'admm'
-- sequential Neural ODE baseline (PyTorch / torchdiffeq)                  -> 'seq'
-- knotted monolithic collocation model (knot at every state jump: a hard  -> 'knotted_mono'
   constraint or, with --knot_type penalty, a penalty in the objective)

This script owns the train/test split and the per-repeat seed derivation; the core is a pure trainer that receives
the resulting trajectories and seed and knows nothing about sweeps or repeats.

The collocation transcription is chosen with --transcription_method (dc | irrdc). IRR-DC adds the
integrated-residual penalty (1/(2 irrdc_param)) * sum_m w_m ||r(t_m)||^2 over an equidistant
residual grid of --num_res_eval_nodes points, and needs one trajectory per ADMM block.

Produces .json file containing, for each T in sweep:
-- wall-clock training time (s)
-- train and test MSEs
-- final train and test MSEs
-- primal and dual residuals at each iteration (for ADMM)
-- trained NN params per model (for forward prediction)

Example (run from the repo root):
    python -m experiments.run_scaling_sweep --benchmark fedbatch \\
        --train_data_path <train csv> --test_data_path <test csv> --results_path <results json> \\
        --T_start 10 --T_end 20 --num_test 30 --consensus_aggregator relaxed --sub_nlp_warmstart consensus
"""
import argparse
from pathlib import Path

import numpy as np

from experiments.benchmarks import BENCHMARKS, get_benchmark
from experiments.training import default_settings, run_training
from experiments.utils import (compute_model_init_seed, compute_test_traj_ids, compute_train_traj_ids, save_results,
                               traj_number)

SPLIT_SEED = 0 # fixes the test set (same for every T and repeat)


def compute_num_blocks(num_train, max_trajs_per_block, min_num_blocks):
    """Block-size rule: at least `min_num_blocks` blocks, and none holding more than
    `max_trajs_per_block` trajectories -> max(min_num_blocks, ceil(T / max_trajs_per_block)), capped at T.
    The T trajectories are then split evenly (block sizes differ by at most one)."""
    return min(num_train, max(min_num_blocks, int(np.ceil(num_train / max_trajs_per_block))))

def compute_admm_iter_budget(num_train, num_blocks, iter_const, iter_floor,
                             s1_iter_per_traj=20, s1_iter_floor=600):
    """ADMM iteration budget, with S = ceil(T / num_blocks) the largest block's trajectory count.

    S >= 2 (multi-block): N = max(iter_floor, ceil(iter_const / S)). Larger blocks reach the
        train-MSE plateau in fewer (but costlier, ~S seconds each) iterations, so N shrinks as S grows.
        Calibrated on the mb_1 sweep (const 1500, floor 80): covers ~92% of train-MSE plateaus overall,
        ~96% for T >= 71 (const 2000: ~96% / ~98%).
    S == 1 (one trajectory per block, B = T blocks): N = max(s1_iter_floor, ceil(s1_iter_per_traj * T)).
        Here the plateau iteration GROWS with T (~4 * T^1.26: medians ~165 / 415 / 1320 at T = 20 / 40 / 80),
        as T single-trajectory fits must be averaged into consensus. Calibrated on the S=1 runs in
        ISAMBARD/ (isambard_9/10 at T=20, run3/4 at T=40-60, run5/6 at T=80; mostly older code):
        (20, 600) covers ~97% of train-MSE plateaus."""
    S = int(np.ceil(num_train / num_blocks))
    if S == 1:
        return max(s1_iter_floor, int(np.ceil(s1_iter_per_traj * num_train)))
    return max(iter_floor, int(np.ceil(iter_const / S)))


def main():
    benchmark = get_benchmark(args.benchmark)
    train_set_sizes = list(range(args.T_start, args.T_end + 1))
    # One hidden layer of width args.hidden_layer_size; input/output pinned to the state dimension.
    state_dim = len(benchmark.state_vars)
    nn_layer_sizes = [state_dim, args.hidden_layer_size, state_dim]
    # methods to train for each (T, repeat), in this order
    methods = [m for m, on in (('admm', args.run_admm_baseline), ('seq', args.run_sequential_baseline),
                               ('mono', args.run_monolithic_baseline), ('knotted_mono', args.run_knotted_baseline)) if on]
    print(f"Scaling sweep on {benchmark.name}: T in {train_set_sizes}, {args.num_training_repeats} repeat(s) per T, "
          f"test set size = {args.num_test}, nn_layer_sizes = {nn_layer_sizes}, methods = {methods}")
    print(f"results -> {args.results_path}")

    # ---------------- settings shared by every (T, repeat): the core's defaults, then the command line ----------------
    base_settings = default_settings(benchmark)
    base_settings['layer_sizes'] = nn_layer_sizes
    base_settings['l2_reg_param'] = args.l2_reg_param
    base_settings['transcription_method'] = args.transcription_method
    base_settings['irrdc_param'] = args.irrdc_param
    base_settings['num_res_eval_nodes'] = args.num_res_eval_nodes
    base_settings['resample_obs'] = args.resample_obs
    if args.min_colloc_nodes is not None:
        base_settings['min_colloc_nodes'] = args.min_colloc_nodes
    if args.colloc_node_density is not None:
        base_settings['colloc_node_density'] = args.colloc_node_density
    base_settings['knot_type'] = args.knot_type
    base_settings['knot_penalty_param'] = args.knot_penalty_param
    base_settings['seq']['use_jumps'] = args.seq_use_jumps
    if args.run_admm_baseline:
        base_settings['admm'].update(consensus_aggregator=args.consensus_aggregator, sub_nlp_warmstart=args.sub_nlp_warmstart)
    base_settings['admm'].update(
        relaxation_alpha=args.relaxation_alpha,
        adaptive_admm_penalty=args.adaptive_penalty,
        rho_max=args.rho_max,
        trajs_per_block=args.trajs_per_block,
        admm_warm_init=args.admm_warm_init,
        # ADMM wall-clock cap: <=0 means "no cap" (run to max_admm_iterations)
        training_clock_budget=args.training_clock_budget if args.training_clock_budget > 0 else None,
    )
    base_settings['admm']['late_solver_options']['mu_init'] = args.late_mu_init  # early solves keep IPOPT's default mu_init

    out = {
        "config": {
            "benchmark": benchmark.name,
            "train_data_path": args.train_data_path,
            "test_data_path": args.test_data_path,
            "state vars": list(benchmark.state_vars),
            "nn_layer_sizes": nn_layer_sizes,
            "methods": methods,
            "num_test_trajectories": args.num_test,
            "train_set_sizes": train_set_sizes,
            "split_seed": SPLIT_SEED,
            "num_training_repeats": args.num_training_repeats,
            "trajs_per_block": args.trajs_per_block,
            # block-size rule (overrides trajs_per_block when set); None -> fixed trajs_per_block
            "block_size_rule": ({"max_trajs_per_block": args.max_trajs_per_block, "min_num_blocks": args.min_num_blocks}
                               if args.block_size_rule else None),
            # ADMM iteration-budget rule (overrides max_admm_iterations when set); None -> fixed budget
            "admm_iter_rule": ({"iter_const": args.admm_iter_const, "iter_floor": args.admm_iter_floor,
                                "s1_iter_per_traj": args.admm_s1_iter_per_traj, "s1_iter_floor": args.admm_s1_iter_floor}
                               if args.admm_iter_rule else None),
            "max_admm_iterations": None if args.admm_iter_rule else args.max_admm_iterations,
            # collocation transcription: 'dc' | 'irrdc'; the IRR-DC hyperparams are None for 'dc'
            "transcription_method": args.transcription_method,
            "irrdc_param": args.irrdc_param,
            "num_res_eval_nodes": args.num_res_eval_nodes,
            # knotted model: 'constraint' (hard knots) | 'penalty' (soft knots, weight knot_penalty_param)
            "knot_type": args.knot_type,
            "knot_penalty_param": args.knot_penalty_param,
            # data misfit (ADMM + monolithic): resampled observations, or raw observations on num_colloc_nodes nodes
            # (None -> one collocation node per observation)
            "resample_obs": args.resample_obs,
            "num_colloc_nodes": args.num_colloc_nodes,
            # everything the core was given (per-run entries - seed, block count, iteration budget - are set in the loop)
            "settings": base_settings,
        },
        # results[str(T)][str(repeat)] = { ...per-run metrics... }
        "results": {},
    }

    # load the train/test CSVs & build the split. With a single file (test path == train path) the test ids are
    # excluded from the training pool. With a separate test file the two sets are independent, so the WHOLE
    # training file is the training pool.
    single_file = args.test_data_path == args.train_data_path
    train_by_id = {traj_number(tr['traj_id']): tr for tr in benchmark.load_trajectories(args.train_data_path)}
    test_by_id = train_by_id if single_file else {traj_number(tr['traj_id']): tr for tr in benchmark.load_trajectories(args.test_data_path)}
    train_file_ids, test_file_ids = sorted(train_by_id), sorted(test_by_id)
    if args.num_test > len(test_file_ids):
        raise ValueError(f"num_test = {args.num_test} exceeds the {len(test_file_ids)} trajectories in {args.test_data_path}.")
    # Test set is fixed across every T and repeat
    test_traj_ids = compute_test_traj_ids(test_file_ids, SPLIT_SEED, args.num_test)
    test_trajs = [test_by_id[tid] for tid in test_traj_ids]
    # ids to hold out of the training pool: only needed when train and test share one file
    train_exclude_ids = test_traj_ids if single_file else []
    train_pool_size = len(set(train_file_ids) - set(train_exclude_ids))
    max_T = train_set_sizes[-1]
    if max_T > train_pool_size:
        raise ValueError(
            f"largest T = {max_T} exceeds the {train_pool_size} training trajectories available in "
            f"{args.train_data_path}" + (f" after excluding the {args.num_test} test trajectory ids." if single_file else ".")
        )

    for T in train_set_sizes:
        out["results"][str(T)] = {}
        for r in range(args.num_training_repeats):
            print(f"\n{'#' * 70}\n# T = {T} training trajectories | repeat {r + 1}/{args.num_training_repeats}\n{'#' * 70}")
            try:
                # Build this run's training set + model-init seed
                train_traj_ids = compute_train_traj_ids(train_file_ids, train_exclude_ids, SPLIT_SEED, r, T)
                train_trajs = [train_by_id[tid] for tid in train_traj_ids]
                settings = {**base_settings, 'admm': dict(base_settings['admm'])}
                settings['model_init_seed'] = compute_model_init_seed(SPLIT_SEED, r)
                # ADMM and monolithic: collocation nodes per trajectory (default: one per observation)
                settings['num_colloc_nodes'] = args.num_colloc_nodes
                if args.num_colloc_nodes is None and not args.resample_obs:
                    settings['num_colloc_nodes'] = len(train_trajs[0]['obs_times'])
                if args.block_size_rule:
                    num_blocks = compute_num_blocks(T, args.max_trajs_per_block, args.min_num_blocks)
                    print(f"Block-size rule: {num_blocks} blocks of "
                          f"{T // num_blocks}-{-(-T // num_blocks)} trajectories")
                else:
                    num_blocks = None # ADMM uses ceil(T / trajs_per_block)
                if args.admm_iter_rule:
                    n_blocks = num_blocks if num_blocks is not None else \
                        min(T, max(1, int(np.ceil(T / args.trajs_per_block))))
                    max_admm_iterations = compute_admm_iter_budget(
                        T, n_blocks, args.admm_iter_const, args.admm_iter_floor,
                        args.admm_s1_iter_per_traj, args.admm_s1_iter_floor)
                    S = int(np.ceil(T / n_blocks))
                    if S == 1:
                        print(f"ADMM iteration-budget rule (S=1): max(ADMM iters) = max({args.admm_s1_iter_floor}, "
                              f"ceil({args.admm_s1_iter_per_traj:g} * {T})) = {max_admm_iterations}")
                    else:
                        print(f"ADMM iteration-budget rule: max(ADMM iters) = max({args.admm_iter_floor}, "
                              f"ceil({args.admm_iter_const:g} / {S})) = {max_admm_iterations}")
                else:
                    max_admm_iterations = args.max_admm_iterations
                settings['admm'].update(num_blocks=num_blocks, max_admm_iterations=max_admm_iterations,
                                        print_hyperparams=(T == train_set_sizes[0] and r == 0))

                # one call of the core per method, all on the same split and from the same initial weights
                runs = {m: run_training(m, train_trajs, test_trajs, settings) for m in methods}

                print("\n" + "=" * 92)
                print(f"Training summary (num_train={T}, num_test={len(test_trajs)})")
                print("-" * 92)
                print(f"{'Method':<32}{'Train (s)':>12}{'Final train MSE':>22}{'Final test MSE':>22}")
                for m, run in runs.items():
                    print(f"{run['label']:<32}{run['train_runtime_s']:>12.2f}{run['final_mses']['train']:>22.6e}{run['final_mses']['test']:>22.6e}")
                print("=" * 92 + "\n")

                admm_run = runs.get('admm')
                block_sizes = admm_run['block_sizes'] if admm_run is not None else None
                histories = lambda key: {m: run[key] for m, run in runs.items() if run[key] is not None}
                out["results"][str(T)][str(r)] = {
                    "T": T,
                    "repeat_index": r,
                    "num_blocks": len(block_sizes) if block_sizes is not None else None,
                    "max_admm_iterations": max_admm_iterations if admm_run is not None else None, # budget used for this T
                    "block_sizes": block_sizes, # S_b: trajectories per ADMM block, in worker order
                    "train_traj_ids": train_traj_ids, # owned by the sweep (the split lives here)
                    "test_traj_ids": test_traj_ids,
                    "train_runtimes": {m: run['train_runtime_s'] for m, run in runs.items()},
                    # final_mses[m] = {train, test, test_std, test_min, test_max, ...}
                    "final_mses": {m: run['final_mses'] for m, run in runs.items()},
                    "mse_histories": histories('mse_history'),
                    "residual_histories": histories('residual_history'),
                    "objective_histories": histories('objective_history'),
                    "solve_infos": histories('solve_info'),
                    # the fitted NN params per model, so trajectories can be predicted from the JSON without retraining
                    "trained_params": {m: run['trained_params'] for m, run in runs.items()},
                }
            except Exception as e:  # keep the sweep alive; record the failure for this (T, repeat)
                out["results"][str(T)][str(r)] = {"T": T, "repeat_index": r, "error": f"{type(e).__name__}: {e}"}
                print(f"  T={T} repeat={r} FAILED: {type(e).__name__}: {e}")
            save_results(args.results_path, out)
            print(f" [saved results through T={T}, repeat={r}]")

    print(f"\nSweep complete. Results in {args.results_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--benchmark", choices=sorted(BENCHMARKS), default="fedbatch",
                        help="Benchmark the CSVs belong to (default fedbatch).")
    parser.add_argument("--train_data_path", "--data_path", dest="train_data_path", type=str, required=True,
                        help="CSV of trajectories to draw the TRAINING sets from (e.g. noisy). "
                             "--data_path is kept as an alias for backwards compatibility.")
    parser.add_argument("--test_data_path", type=str, default=None,
                        help="CSV of trajectories to draw the fixed TEST set from (e.g. noise-free). "
                             "Defaults to --train_data_path, i.e. the original single-file train/test split. "
                             "With a separate test file the whole training file is used as the training pool.")
    parser.add_argument("--results_path", type=Path, required=True,
                        help="Path to write the results .json (parent dirs created as needed).")
    parser.add_argument("--num_test", type=int, default=75,
                        help="Size of the fixed test set, drawn once from the test file (default 75).")
    parser.add_argument("--T_start", "--B_start", dest="T_start", type=int, metavar="T_START", required=True,
                        help="Smallest training-set size T (number of trajectories) in the sweep. "
                             "--B_start is kept as an alias for backwards compatibility.")
    parser.add_argument("--T_end", "--B_end", dest="T_end", type=int, metavar="T_END", required=True,
                        help="Largest training-set size T (number of trajectories) in the sweep. "
                             "--B_end is kept as an alias for backwards compatibility.")
    parser.add_argument("--hidden_layer_size", type=int, default=16,
                        help="Width of the single hidden layer in the NN vector field (default 16). "
                             "The network is [state_dim, hidden_layer_size, state_dim].")
    parser.add_argument("--num_training_repeats", type=int, default=1,
                        help="Repeats per T (default 1). Each repeat uses a different training-subset "
                             "permutation and a different model initialisation, with a fixed test set, "
                             "so the spread across repeats gives a CI at each T.")
    parser.add_argument("--trajs_per_block", "--num_batches_per_subp", dest="trajs_per_block", type=int, default=1,
                        help="Multi-block ADMM: number of trajectories (S) stitched block-diagonally "
                                "into each ADMM block. 1 (default) is classic consensus ADMM (one "
                                "block per trajectory); >= T is a single block, i.e. the monolithic NLP. "
                                "num_blocks = ceil(T / trajs_per_block), split evenly via np.array_split. "
                                "Ignored when --block_size_rule is on. (Alias: --num_batches_per_subp.)")
    parser.add_argument("--block_size_rule", "--subp_size_rule", dest="block_size_rule",
                        action=argparse.BooleanOptionalAction, default=False,
                        help="ADMM-only: set the block count B per T by the block-size rule "
                             "num_blocks = max(min_num_blocks, ceil(T / max_trajs_per_block)), split evenly, "
                             "instead of a fixed --trajs_per_block (default off). (Alias: --subp_size_rule.)")
    parser.add_argument("--max_trajs_per_block", "--max_trajs_per_subp", dest="max_trajs_per_block", type=int, default=20,
                        help="Block-size rule: max trajectories per block (default 20). (Alias: --max_trajs_per_subp.)")
    parser.add_argument("--min_num_blocks", "--min_num_subp", dest="min_num_blocks", type=int, default=4,
                        help="Block-size rule: min number of blocks (default 4). (Alias: --min_num_subp.)")
    parser.add_argument("--rho_max", type=float, default=50,
                        help="ADMM-only: upper clamp on the adaptive penalty ρ (default 50). Lower clamp is 0.1.")
    parser.add_argument("--late_mu_init", type=float, default=0.1,
                        help="ADMM-only: IPOPT mu_init for the late sub-NLP solves (default 0.1 = IPOPT's "
                             "default). Early solves and the monolith are unaffected.")
    parser.add_argument("--l2_reg_param", type=float, default=1e-3,
                        help="L2 regularisation weight ν on the NN parameters (default 1e-3). "
                             "Applied to the ADMM and monolithic objectives.")
    parser.add_argument("--transcription_method", type=str, choices=("dc", "irrdc"), default="dc",
                        help="Collocation transcription for the ADMM and monolithic models. 'dc' (default) = direct collocation; "
                             "'irrdc' = DC plus the integrated-residual penalty "
                             "(1/(2 irrdc_param)) * sum_m w_m ||dY/dt(t_m) - NN(Y(t_m))||^2 over an "
                             "equidistant residual grid. Requires --irrdc_param and --num_res_eval_nodes, "
                             "and one trajectory per block (--trajs_per_block 1, no "
                             "--block_size_rule).")
    parser.add_argument("--irrdc_param", type=float, default=None,
                        help="IRR-DC: residual penalty weight μ; the penalty is scaled by 1/(2μ), so a "
                             "LARGER μ gives a WEAKER residual term. Required with --transcription_method irrdc.")
    parser.add_argument("--num_res_eval_nodes", type=int, default=None,
                        help="IRR-DC: number of equidistant residual-evaluation nodes on [0, end_time] "
                             "(per phase for the knotted model). Required with --transcription_method irrdc.")
    parser.add_argument("--resample_obs", action=argparse.BooleanOptionalAction, default=False,
                        help="Data misfit of the ADMM and monolithic models. Off (default): fit the collocation "
                             "polynomial to the raw observations at their observation times. On: resample the "
                             "observations onto the collocation nodes with a cubic spline and fit node by node "
                             "(one collocation node per observation).")
    parser.add_argument("--num_colloc_nodes", type=int, default=None,
                        help="Collocation nodes per trajectory for the ADMM and monolithic models when "
                             "--resample_obs is off (default: one per observation). Not allowed with --resample_obs, "
                             "which always uses one node per observation.")
    parser.add_argument("--min_colloc_nodes", type=int, default=None,
                        help="Knotted model: nodes every phase gets, whatever its length (default: the benchmark's).")
    parser.add_argument("--colloc_node_density", type=float, default=None,
                        help="Knotted model: extra nodes per unit time of a phase (default: the benchmark's).")
    parser.add_argument("--training_clock_budget", type=float, default=60,
                        help="ADMM-only: wall-clock cap PER (T, repeat) run, in minutes (default 60). "
                             "Pass 0 (or any value <=0) for no cap, i.e. run to --max_admm_iterations. "
                             "Ignored when the ADMM baseline is not trained.")
    parser.add_argument("--max_admm_iterations", type=int, default=2000,
                        help="ADMM-only: hard cap on the number of consensus iterations per run "
                             "(default 2000). Ignored when the ADMM baseline is not trained, or when "
                             "--admm_iter_rule is on.")
    parser.add_argument("--admm_iter_rule", action=argparse.BooleanOptionalAction, default=False,
                        help="ADMM-only: set the iteration cap per T as max(admm_iter_floor, "
                             "ceil(admm_iter_const / S)), S = largest block size, instead of a fixed "
                             "--max_admm_iterations (default off). The wall-clock budget still applies.")
    parser.add_argument("--admm_iter_const", type=float, default=1500,
                        help="Iteration-budget rule: constant in ceil(const / S) (default 1500).")
    parser.add_argument("--admm_iter_floor", type=int, default=80,
                        help="Iteration-budget rule: minimum number of ADMM iterations (default 80).")
    parser.add_argument("--admm_s1_iter_per_traj", type=float, default=20,
                        help="Iteration-budget rule, S=1 case (one trajectory per block): iterations per "
                             "training trajectory in max(admm_s1_iter_floor, ceil(admm_s1_iter_per_traj * T)) "
                             "(default 20).")
    parser.add_argument("--admm_s1_iter_floor", type=int, default=600,
                        help="Iteration-budget rule, S=1 case: minimum number of ADMM iterations (default 600).")
    parser.add_argument("--consensus_aggregator", type=str, default=None,
                        help="ADMM consensus aggregator: 'mean' | 'relaxed'. Required when the ADMM baseline is trained.")
    parser.add_argument("--sub_nlp_warmstart", "--subproblem_warmstart", dest="sub_nlp_warmstart", type=str, default=None,
                        help="Warm start of each block's sub-NLP: 'consensus' | 'relaxed' | 'previous'. "
                             "Required when the ADMM baseline is trained. (Alias: --subproblem_warmstart.)")
    parser.add_argument("--relaxation_alpha", type=float, default=1.5,
                        help="Boyd relaxation factor α for the 'relaxed' aggregator: "
                             "θ̂ = α·θ + (1-α)·z. α<1 damps spikes, α=1 is plain mean, α>1 over-relaxes "
                             "(accelerates). Only used when --consensus_aggregator=relaxed (default 1.5).")
    parser.add_argument("--run_admm_baseline", action=argparse.BooleanOptionalAction, default=True,
                        help="Train the ADMM consensus model (default on; --no-run_admm_baseline to skip).")
    parser.add_argument("--run_monolithic_baseline", action=argparse.BooleanOptionalAction, default=True,
                        help="Train the monolithic collocation model (default on; --no-run_monolithic_baseline to skip).")
    parser.add_argument("--run_sequential_baseline", action=argparse.BooleanOptionalAction, default=False,
                        help="Train the sequential torchdiffeq baseline (default OFF; --run_sequential_baseline to enable).")
    parser.add_argument("--run_knotted_baseline", action=argparse.BooleanOptionalAction, default=False,
                        help="Train the knotted monolithic model, with a knot at every known state jump: hard, or soft "
                             "with --knot_type penalty (default OFF; --run_knotted_baseline to enable).")
    parser.add_argument("--knot_type", type=str, choices=("constraint", "penalty"), default="constraint",
                        help="Knotted model: how the knot condition x+ = x- + a e_jump at every known state jump enters "
                             "the NLP. 'constraint' (default) = an equality constraint (hard knot); 'penalty' = no knot "
                             "constraint, the objective gains knot_penalty_param * sum_knots ||x+ - x- - a e_jump||^2.")
    parser.add_argument("--knot_penalty_param", type=float, default=0.1,
                        help="Knotted model with --knot_type penalty: weight of the knot penalty (default 0.1).")
    parser.add_argument("--seq_use_jumps", action="store_true", default=False,
                        help="Sequential baseline: restart the solver at each known state jump (default: jumps ignored).")
    parser.add_argument("--adaptive_penalty", action=argparse.BooleanOptionalAction, default=True,
                        help="Adaptive penalty via Boyd residual balancing (default on). Pass --no-adaptive-penalty "
                             "for a fixed penalty run (ρ stays at its initial value).")
    parser.add_argument("--admm_warm_init", action="store_true", default=False,
                        help="ADMM: warm-start every block from a first-trajectory warmup solve. Omit for "
                             "the default cold per-worker (seeded) Xavier init.")
    args = parser.parse_args()
    if args.test_data_path is None:
        args.test_data_path = args.train_data_path  # single-file split (original behaviour)
    if args.run_admm_baseline and (args.consensus_aggregator is None or args.sub_nlp_warmstart is None):
        parser.error("--consensus_aggregator and --sub_nlp_warmstart are required when the ADMM baseline is trained "
                     "(pass --no-run_admm_baseline to skip it).")
    if args.resample_obs and args.num_colloc_nodes is not None:
        parser.error("--num_colloc_nodes cannot be combined with --resample_obs (resampling uses one node per observation).")
    if args.transcription_method == "irrdc":
        if args.irrdc_param is None or args.num_res_eval_nodes is None:
            parser.error("--transcription_method irrdc requires --irrdc_param and --num_res_eval_nodes.")
        if args.run_admm_baseline and (args.block_size_rule or args.trajs_per_block > 1):
            parser.error("--transcription_method irrdc needs one trajectory per ADMM block: "
                         "use --trajs_per_block 1 and omit --block_size_rule.")
    main()
