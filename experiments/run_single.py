"""
One training run: train one model on a benchmark's training file and score it on its test file.

Loads the two CSVs with the benchmark's loader, optionally picks a random subset of each, calls the core
(training.run_training) once, and writes the result, the settings and the chosen trajectories to one JSON file.
For a monolithic solve (mono, knotted_mono) the full IPOPT log is also saved, as a Markdown file with the results
file's name (<name>.md) in the benchmark's results folder (data/<benchmark folder>/results/).

--method chooses the model (see training.py): mono | knotted_mono | admm | seq.
Settings left out take the benchmark's defaults (benchmarks.py) or the core's (training.default_settings).
The training and test CSV files must be given: there is no default dataset.

Examples (run from the repo root):
    python -m experiments.run_single --benchmark vdpo --method knotted_mono \\
        --train_data_path data/vdpo/raw_data/vdpo_train_state_20trajs_30obs_5events_0.2noise.csv \\
        --test_data_path data/vdpo/raw_data/vdpo_test_state_10trajs_30obs_5events_0.0noise.csv \\
        --results_path data/vdpo/results/knotted.json --colloc_node_density 2.5 --num_train 5

    python -m experiments.run_single --benchmark fedbatch --method mono \\
        --train_data_path data/fedbatch_reactor/raw_data/fedbatch_train_state_50trajs_15obs_5events_0.01noise_0.05floor.csv \\
        --test_data_path data/fedbatch_reactor/raw_data/fedbatch_test_state_30trajs_15obs_5events_0.0noise_0.0floor.csv \\
        --results_path data/fedbatch_reactor/results/mono.json --num_train 10 --num_test 10
"""
import argparse
import os
import tempfile
from pathlib import Path

from experiments.benchmarks import BENCHMARKS, get_benchmark
from experiments.training import METHODS, default_settings, run_training
from experiments.utils import choose_trajs, save_results, write_ipopt_log_markdown


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--benchmark", required=True, choices=sorted(BENCHMARKS))
    p.add_argument("--method", required=True, choices=METHODS, help="Model to train.")
    p.add_argument("--train_data_path", type=Path, required=True, help="Training CSV from the benchmark's generator.")
    p.add_argument("--test_data_path", type=Path, required=True, help="Test CSV from the benchmark's generator.")
    p.add_argument("--results_path", type=Path, required=True, help="Output .json (parent dirs are created).")
    p.add_argument("--num_train", type=int, default=None, help="Training trajectories to use (default: all in the file).")
    p.add_argument("--num_test", type=int, default=None, help="Test trajectories to use (default: all in the file).")
    p.add_argument("--split_seed", type=int, default=0, help="Seed for the random choice of train/test subsets.")
    p.add_argument("--model_init_seed", type=int, default=0, help="Seed for the NN parameter initialisation.")
    p.add_argument("--hidden_layer_size", type=int, default=16)
    p.add_argument("--num_hidden_layers", type=int, default=1)
    p.add_argument("--l2_reg_param", type=float, default=None)
    # collocation models
    p.add_argument("--min_colloc_nodes", type=int, default=None,
                   help="Chebyshev-Lobatto nodes every phase gets, whatever its length (n_min, at least 3).")
    p.add_argument("--colloc_node_density", type=float, default=None,
                   help="Extra nodes per unit time (rho): a phase of length dtau gets n_min + ceil(rho * dtau) nodes. "
                        "mono and admm have one phase per trajectory: its whole time span.")
    p.add_argument("--num_colloc_nodes", type=int, default=None,
                   help="mono, admm: nodes per trajectory, instead of the node rule.")
    p.add_argument("--resample_obs", action="store_true",
                   help="mono, admm: resample the observations onto the collocation nodes with a cubic spline.")
    p.add_argument("--knot_type", choices=("constraint", "penalty"), default=None,
                   help="knotted_mono: how the knot condition x+ = x- + a e_jump at every known state jump enters the NLP. "
                        "constraint (default): an equality constraint (hard knot). penalty: no knot constraint; the "
                        "objective gains knot_penalty_param * sum_knots ||x+ - x- - a e_jump||^2 (soft knot).")
    p.add_argument("--knot_penalty_param", type=float, default=None,
                   help="knotted_mono with --knot_type penalty: weight of the knot penalty (default 0.1).")
    p.add_argument("--param_bound", type=float, default=None)
    p.add_argument("--state_bounds", type=float, nargs=2, default=None, metavar=("LO", "HI"))
    p.add_argument("--transcription_method", choices=("dc", "irrdc"), default=None)
    p.add_argument("--irrdc_param", type=float, default=None, help="IRR-DC penalty weight mu; term is (1/(2 mu)) * integral ||r||^2.")
    p.add_argument("--num_res_eval_nodes", type=int, default=None, help="IRR-DC residual-evaluation nodes (per phase for knotted_mono).")
    # IPOPT options of the monolithic solves
    p.add_argument("--max_iter", type=int, default=None)
    p.add_argument("--tol", type=float, default=None)
    p.add_argument("--acceptable_tol", type=float, default=None)
    p.add_argument("--acceptable_iter", type=int, default=None)
    p.add_argument("--print_level", type=int, default=None)
    # admm
    p.add_argument("--trajs_per_block", type=int, default=None, help="admm: trajectories per block.")
    p.add_argument("--num_blocks", type=int, default=None, help="admm: number of blocks (overrides --trajs_per_block).")
    p.add_argument("--max_admm_iterations", type=int, default=None)
    p.add_argument("--training_clock_budget", type=float, default=None, help="admm: wall-clock cap in minutes (<= 0: no cap).")
    # seq
    p.add_argument("--seq_use_jumps", action="store_true", help="seq: restart the solver at each known state jump.")
    p.add_argument("--seq_num_epochs", type=int, default=None)
    args = p.parse_args()

    # ---------------- data ----------------
    benchmark = get_benchmark(args.benchmark)
    train_all = benchmark.load_trajectories(str(args.train_data_path))
    test_all = benchmark.load_trajectories(str(args.test_data_path))
    train_names = choose_trajs([t['traj_id'] for t in train_all], args.num_train, args.split_seed)
    test_names = choose_trajs([t['traj_id'] for t in test_all], args.num_test, args.split_seed + 1)
    train_trajs = [t for t in train_all if t['traj_id'] in set(train_names)]
    test_trajs = [t for t in test_all if t['traj_id'] in set(test_names)]
    print(f"Train: {len(train_trajs)} trajectories from {args.train_data_path.name} | "
          f"Test: {len(test_trajs)} from {args.test_data_path.name}")

    # ---------------- settings: the defaults, then whatever was given on the command line ----------------
    settings = default_settings(benchmark)
    state_dim = len(benchmark.state_vars)
    settings['layer_sizes'] = [state_dim] + [args.hidden_layer_size] * args.num_hidden_layers + [state_dim]
    settings['model_init_seed'] = args.model_init_seed
    settings['resample_obs'] = args.resample_obs
    settings['seq']['use_jumps'] = args.seq_use_jumps
    for key in ('l2_reg_param', 'min_colloc_nodes', 'colloc_node_density', 'num_colloc_nodes', 'param_bound',
                'transcription_method', 'irrdc_param', 'num_res_eval_nodes', 'knot_type', 'knot_penalty_param'):
        if getattr(args, key) is not None:
            settings[key] = getattr(args, key)
    if args.state_bounds is not None:
        settings['state_bounds'] = tuple(args.state_bounds)
    for key in ('max_iter', 'tol', 'acceptable_tol', 'acceptable_iter', 'print_level'):
        if getattr(args, key) is not None:
            settings['ipopt_options'][key] = getattr(args, key)
    for key in ('trajs_per_block', 'num_blocks', 'max_admm_iterations'):
        if getattr(args, key) is not None:
            settings['admm'][key] = getattr(args, key)
    if args.training_clock_budget is not None:
        settings['admm']['training_clock_budget'] = args.training_clock_budget if args.training_clock_budget > 0 else None
    if args.seq_num_epochs is not None:
        settings['seq']['num_epochs'] = args.seq_num_epochs

    # ---------------- IPOPT log of a monolithic solve ----------------
    # IPOPT writes its own log (what print_level 5 shows on screen) to a file. It cannot take a path with a space in
    # it, so it writes to a temporary file, which is saved as Markdown in the benchmark's results folder after the run.
    ipopt_log, ipopt_log_md = None, None
    if args.method in ('mono', 'knotted_mono'):
        ipopt_log_md = benchmark.results_dir / f"{args.results_path.stem}.md"
        fd, ipopt_log = tempfile.mkstemp(suffix=".log")
        os.close(fd)

    # ---------------- train and save ----------------
    log_options = {} if ipopt_log is None else {'output_file': ipopt_log, 'file_print_level': 5}
    run = run_training(args.method, train_trajs, test_trajs,
                       {**settings, 'ipopt_options': {**settings['ipopt_options'], **log_options}})
    results = {
        "config": {**{k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}, "settings": settings,
                   "ipopt_log_path": None if ipopt_log_md is None else str(ipopt_log_md)},
        "train_trajs": train_names, "test_trajs": test_names,
        "run": run,
    }
    save_results(args.results_path, results)
    if ipopt_log is not None:
        mses, info = run['final_mses'], run['solve_info'] or {}
        write_ipopt_log_markdown(ipopt_log, ipopt_log_md, title=f"IPOPT log: {args.results_path.stem}", details={
            "Benchmark": benchmark.name,
            "Model": f"{run['label']} (`{args.method}`), network {settings['layer_sizes']}, model_init_seed {args.model_init_seed}",
            "Training data": f"{len(train_trajs)} trajectories from `{args.train_data_path}`",
            "Test data": f"{len(test_trajs)} trajectories from `{args.test_data_path}`",
            "Results file": f"`{args.results_path}`",
            "Collocation grid": f"{run['num_nodes_total']} nodes in {run['num_phases']} phases",
            **({} if args.method != 'knotted_mono' else {"Knots": (
                ("hard (equality constraint)" if settings['knot_type'] == 'constraint' else
                 f"soft (penalty, weight {settings['knot_penalty_param']:g})")
                + ("" if run['knot_gap_rms'] is None else f", RMS gap {run['knot_gap_rms']:.3e}"))}),
            "Outcome": f"{info.get('termination_condition', '-')} after {run['train_runtime_s']:.1f} s",
            "Rollout MSE": f"train {mses['train']:.3e}, test {mses['test']:.3e}",
        })
        os.remove(ipopt_log)

    # ---------------- summary ----------------
    mses, info = run['final_mses'], run['solve_info'] or {}
    fmt = lambda v, width, spec: f"{'-':>{width}}" if v is None else f"{v:>{width}{spec}}"  # '-' where a method has no value
    rollout = "rollout with the known state jumps" if run['jumps_in_rollout'] else "continuous rollout, state jumps not applied"
    print("\n" + "=" * 100)
    print(f"Summary: {run['label']} model on {benchmark.name}, {len(train_trajs)} train / {len(test_trajs)} test trajectories; MSE by {rollout}")
    print("-" * 100)
    print(f"{'nodes':>8}{'train (s)':>11}{'termination':>18}{'train MSE':>15}{'test MSE':>15}{'test std':>12}{'test max':>12}")
    print(f"{fmt(run['num_nodes_total'], 8, 'd')}{run['train_runtime_s']:>11.1f}{info.get('termination_condition', '-'):>18}"
          f"{fmt(mses['train'], 15, '.3e')}{fmt(mses['test'], 15, '.3e')}{fmt(mses['test_std'], 12, '.2e')}{fmt(mses['test_max'], 12, '.2e')}")
    print("=" * 100)
    print(f"Saved {args.results_path}")
    if ipopt_log_md is not None:
        print(f"Saved IPOPT log {ipopt_log_md}")


if __name__ == "__main__":
    main()
