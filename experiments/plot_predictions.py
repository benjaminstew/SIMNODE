"""Plot a trained neural ODE's predictions against test-set trajectories, one panel per state.

One results file: several test trajectories, one colour per trajectory.
Several results files: the models' predictions of ONE test trajectory overlaid, one colour per model.

Examples (run from the repo root):
    python -m experiments.plot_predictions --results_path data/vdpo/results/knotted.json --trajs 0 3 7
    python -m experiments.plot_predictions --results_path data/vdpo/results/knotted.json --trajs 0 3 --save
    python -m experiments.plot_predictions --results_path a.json b.json c.json --labels "T = 10" "T = 20" "T = 30" --trajs 0
"""
import argparse
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from experiments.benchmarks import get_benchmark
from experiments.utils import TrainedNODE, load_results

NCOLS = 4  # panels per row, for a benchmark with more than two states
# one colour per trajectory, in this fixed order (colour-blind-safe for neighbours in the list)
COLOURS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, MUTED, GRID = "#0b0b0b", "#6b6a66", "#e1e0d9"
POINTS_PER_PIECE = 400  # resolution of the prediction curve between two state jumps


def predict(node: TrainedNODE, tr: dict, apply_jumps: bool, eval_opts: dict):
    """
    Roll the trained network out over one trajectory's time span, from its first observation.

    Returns:
        pieces: list of (t, Y), the prediction on a fine grid, one entry per piece between two jumps. A piece
                after a jump starts at the jump time with the post-jump state, so the jump shows as a break.
        mse:    mean squared error of the prediction at the trajectory's observation times
    """
    t_obs, Y_obs = tr['obs_times'], tr['Y_obs']
    jump_times = tr['feed_times'] if apply_jumps else np.empty(0)
    jump_amounts = tr['feed_amounts'] if apply_jumps else np.empty(0)
    inside = (jump_times > t_obs[0]) & (jump_times < t_obs[-1])
    jump_times, jump_amounts = jump_times[inside], jump_amounts[inside]
    edges = np.concatenate([[t_obs[0]], jump_times, [t_obs[-1]]])
    # one rollout on the observation times and the fine grid together; a time equal to a jump time gets the PRE-jump state
    t_all = np.unique(np.concatenate([t_obs] + [np.linspace(lo, hi, POINTS_PER_PIECE) for lo, hi in zip(edges[:-1], edges[1:])]))
    Y_all = node.get_predicted_trajectory(Y_obs[0], t_all, jump_times, jump_amounts, **eval_opts)
    mse = float(np.mean((Y_all[np.isin(t_all, t_obs)] - Y_obs) ** 2))

    pieces = []
    for p, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        mask = (t_all > lo) & (t_all <= hi) if p > 0 else (t_all >= lo) & (t_all <= hi)
        t, Y = t_all[mask], Y_all[mask]
        if p > 0:  # start the piece at the jump: the pre-jump state plus the jump
            start = Y_all[t_all == lo][0].copy()
            start[node.jump_state_idx] += jump_amounts[p - 1]
            t, Y = np.concatenate([[lo], t]), np.vstack([start, Y])
        pieces.append((t, Y))
    return pieces, mse


def plot_predictions(node, trajs: list[dict], state_vars, apply_jumps: bool, eval_opts: dict,
                     jump_name: str = "state jump", title: str | None = None, out_path=None,
                     model_names: list[str] | None = None, clip_to_data: bool = False):
    """
    Overlay predictions and test observations (trajs: loader dicts), one panel per state.
    Two states are stacked in one column; more are laid out NCOLS to a row.

    node is one TrainedNODE or a list of them:
        one model:      its predictions of all of trajs, one colour per trajectory
        several models: their predictions of the single trajectory in trajs, one colour per model (named by
                        model_names); the observations and jump times are drawn once, in black and grey
    clip_to_data: limit each panel's y-axis to the range of the observations, widened by half that range on each
                  side, so that a diverging prediction leaves the panel instead of flattening everything else.

    Returns:
        The matplotlib Figure.
    """
    nodes = list(node) if isinstance(node, (list, tuple)) else [node]
    by_model = len(nodes) > 1
    if by_model and len(trajs) != 1:
        raise ValueError(f"Several models are compared on one trajectory; got {len(trajs)} trajectories.")
    if by_model and (model_names is None or len(model_names) != len(nodes)):
        raise ValueError("Several models need one name each (model_names).")
    if max(len(nodes), len(trajs)) > len(COLOURS):
        raise ValueError(f"At most {len(COLOURS)} curves can be told apart by colour; got {max(len(nodes), len(trajs))}.")
    # one (model, trajectory, legend name) per colour
    curves = ([(n, trajs[0], name) for n, name in zip(nodes, model_names)] if by_model
              else [(nodes[0], tr, tr['traj_id']) for tr in trajs])

    stacked = len(state_vars) <= 2
    if stacked:
        fig, grid = plt.subplots(len(state_vars), 1, figsize=(9.0, 5.6), sharex=True, squeeze=False)
    else:
        nrows = int(np.ceil(len(state_vars) / NCOLS))
        fig, grid = plt.subplots(nrows, NCOLS, figsize=(3.4 * NCOLS, 2.9 * nrows + 0.9), sharex=True, squeeze=False)
    axes, spare = grid.ravel()[:len(state_vars)], grid.ravel()[len(state_vars):]
    labels = []
    for c, ((nd, tr, name), colour) in enumerate(zip(curves, COLOURS)):
        pieces, mse = predict(nd, tr, apply_jumps, eval_opts)
        labels.append(f"{name} (MSE {mse:.2e})")
        print(f"{name}: prediction MSE {mse:.3e}")
        data_colour = INK if by_model else colour
        for d, ax in enumerate(axes):
            for t, Y in pieces:
                ax.plot(t, Y[:, d], color=colour, lw=2.0 if not by_model else 1.6, zorder=2)
            if by_model and c > 0:  # the one trajectory's observations and jumps are already drawn
                continue
            ax.plot(tr['obs_times'], tr['Y_obs'][:, d], ls="none", marker="o", ms=6, color=data_colour, mec="white", mew=1.0,
                    zorder=3)
            for t in tr['feed_times']:
                ax.axvline(t, color=MUTED if by_model else colour, lw=1.0, alpha=0.45, zorder=1)
    if clip_to_data:
        for d, ax in enumerate(axes):
            lo = min(tr['Y_obs'][:, d].min() for tr in trajs)
            hi = max(tr['Y_obs'][:, d].max() for tr in trajs)
            ax.set_ylim(lo - 0.5 * (hi - lo), hi + 0.5 * (hi - lo))

    for i, (ax, name) in enumerate(zip(axes, state_vars)):
        if stacked:
            ax.set_ylabel(name, color=INK, rotation=0, labelpad=12, fontsize=12)
        else:
            ax.set_title(name, color=INK, fontsize=11, loc="left")
        ax.grid(True, axis="y", color=GRID, lw=0.8)  # no vertical grid: vertical lines are state jumps
        ax.set_axisbelow(True)
        ax.tick_params(colors=MUTED, length=0)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID)
        if i + grid.shape[1] >= len(axes):  # time axis on the lowest panel of each column
            ax.set_xlabel("Time", color=INK)
            ax.tick_params(labelbottom=True)
    for ax in spare:
        ax.set_visible(False)

    # legend: first what the marks mean, then the trajectory colours with their MSE
    rollout = f"piecewise rollout, restarted at each {jump_name}" if apply_jumps else f"continuous rollout, no {jump_name} applied"
    marks = [Line2D([], [], color=MUTED, lw=2.0, label=f"prediction ({rollout})"),
             Line2D([], [], ls="none", marker="o", ms=6, color=INK if by_model else MUTED, label="test set (true states)")]
    if any(len(tr['feed_times']) for tr in trajs):
        marks.append(Line2D([], [], ls="none", marker="|", ms=11, mew=1.0, color=MUTED, label=f"{jump_name} (state jump)"))
    marks_y, names_y, top = (0.955, 0.915, 0.985) if stacked else (0.955, 0.92, 0.96)
    fig.legend(handles=marks, loc="upper center", bbox_to_anchor=(0.5, marks_y), ncol=len(marks),
               frameon=False, fontsize=9, labelcolor=INK, handlelength=1.6, columnspacing=1.4)
    names = [Line2D([], [], color=c, lw=2.0, marker=None if by_model else "o", ms=5, mec="white", mew=0.8, label=l)
             for l, c in zip(labels, COLOURS)]
    ncol = min(len(names), 4)
    names = [h for c in range(ncol) for h in names[c::ncol]]  # the legend fills column by column: reorder to read row by row
    fig.legend(handles=names, loc="upper center", bbox_to_anchor=(0.5, names_y), ncol=ncol,
               frameon=False, fontsize=9, labelcolor=INK, handlelength=1.6, columnspacing=1.4)
    if title is not None:
        fig.suptitle(title, color=INK, fontsize=11, x=0.5, y=0.985)
    fig.tight_layout(rect=(0, 0, 1, top - (0.04 if stacked else 0.035) * int(np.ceil(len(names) / 4))))  # room for the two legends
    if out_path is not None:
        fig.savefig(out_path, dpi=200)
        print(f"Saved -> {out_path}")
    return fig


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results_path", type=Path, nargs="+", required=True,
                        help="Results .json written by run_single.py. Several files: their models are compared on one "
                             f"test trajectory (at most {len(COLOURS)}).")
    parser.add_argument("--labels", nargs="+", default=None,
                        help="With several results files: a legend name for each (default: the file names).")
    parser.add_argument("--trajs", nargs="+", required=True,
                        help=f"Test-set trajectories to predict and plot, e.g. 0 3 7 (at most {len(COLOURS)}); "
                             "exactly one with several results files.")
    parser.add_argument("--test_data_path", type=Path, default=None,
                        help="Test CSV (default: the one recorded in the results file).")
    parser.add_argument("--clip_to_data", action="store_true",
                        help="Limit each y-axis to the range of the test data plus half that range on each side "
                             "(a diverging prediction then leaves the panel).")
    parser.add_argument("--save", nargs="?", const=True, default=None, metavar="PATH",
                        help="Save the figure instead of showing it; without PATH, a PNG next to the (first) results file.")
    args = parser.parse_args()

    paths = args.results_path
    by_model = len(paths) > 1
    all_results = [load_results(path) for path in paths]
    run, config = all_results[0]["run"], all_results[0]["config"]
    benchmark = get_benchmark(config["benchmark"])
    test_csv = args.test_data_path or Path(config["test_data_path"])
    ids = list(dict.fromkeys(t.replace("Batch_", "") for t in args.trajs))  # '5' and 'Batch_5' both -> '5'; drop repeats
    model_names = None
    if by_model:
        if len(ids) != 1:
            parser.error(f"Several results files are compared on one test trajectory; got --trajs {' '.join(ids)}.")
        model_names = args.labels or [path.stem for path in paths]
        if len(model_names) != len(paths):
            parser.error(f"--labels needs one name per results file ({len(paths)}); got {len(model_names)}.")
        for path, res in zip(paths, all_results):  # one rollout and one test set for all the models
            for key, got, want in (("benchmark", res["config"]["benchmark"], config["benchmark"]),
                                   ("jumps_in_rollout", res["run"]["jumps_in_rollout"], run["jumps_in_rollout"]),
                                   ("eval_opts", res["run"]["eval_opts"], run["eval_opts"])):
                if got != want:
                    parser.error(f"{path} differs from {paths[0]} in {key}: {got} vs {want}.")
            if args.test_data_path is None and res["config"]["test_data_path"] != config["test_data_path"]:
                parser.error(f"{path} was tested on {res['config']['test_data_path']}, not {config['test_data_path']}; "
                             "name one test set with --test_data_path.")
            if not res["run"]["solve_info"].get("solution_loaded", True):
                print(f"WARNING: {path} holds no solution (its solve failed): its weights are the untrained initial ones.")
    elif args.labels is not None:
        parser.error("--labels names the models of several results files; one was given.")
    nodes = [TrainedNODE(res["run"]["trained_params"], res["config"]["settings"]["jump_state_idx"]) for res in all_results]
    trajs = benchmark.load_trajectories(str(test_csv), ids)

    out_path = None
    if args.save is True:
        name = (f"{paths[0].stem}_and_{len(paths) - 1}_more_predictions_traj_{ids[0]}.png" if by_model
                else f"{paths[0].stem}_predictions_trajs_{'_'.join(ids)}.png")
        out_path = paths[0].with_name(name)
    elif args.save is not None:
        out_path = Path(args.save)
    print(f"Results: {', '.join(str(path) for path in paths)} | test set: {test_csv}")
    title = (f"{len(paths)} {run['label']} models  ·  test trajectory {trajs[0]['traj_id']}" if by_model
             else f"{paths[0].stem}  ·  {run['label']} model")
    plot_predictions(nodes if by_model else nodes[0], trajs, benchmark.state_vars, apply_jumps=run["jumps_in_rollout"],
                     eval_opts=run["eval_opts"], jump_name=benchmark.jump_name, title=title, out_path=out_path,
                     model_names=model_names, clip_to_data=args.clip_to_data)
    if out_path is None:
        plt.show()
