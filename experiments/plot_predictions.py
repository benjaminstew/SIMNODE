"""Plot a trained neural ODE's predictions against test-set trajectories, one panel per state.

Examples (run from the repo root):
    python -m experiments.plot_predictions --results_path data/vdpo/results/knotted.json --trajs 0 3 7
    python -m experiments.plot_predictions --results_path data/vdpo/results/knotted.json --trajs 0 3 --save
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


def plot_predictions(node: TrainedNODE, trajs: list[dict], state_vars, apply_jumps: bool, eval_opts: dict,
                     jump_name: str = "state jump", title: str | None = None, out_path=None):
    """
    Overlay the predictions and test observations of the given trajectories (loader dicts), one panel per state.
    Two states are stacked in one column; more are laid out NCOLS to a row.

    Returns:
        The matplotlib Figure.
    """
    if len(trajs) > len(COLOURS):
        raise ValueError(f"At most {len(COLOURS)} trajectories can be told apart by colour; got {len(trajs)}.")

    stacked = len(state_vars) <= 2
    if stacked:
        fig, grid = plt.subplots(len(state_vars), 1, figsize=(9.0, 5.6), sharex=True, squeeze=False)
    else:
        nrows = int(np.ceil(len(state_vars) / NCOLS))
        fig, grid = plt.subplots(nrows, NCOLS, figsize=(3.4 * NCOLS, 2.9 * nrows + 0.9), sharex=True, squeeze=False)
    axes, spare = grid.ravel()[:len(state_vars)], grid.ravel()[len(state_vars):]
    labels = []
    for tr, colour in zip(trajs, COLOURS):
        pieces, mse = predict(node, tr, apply_jumps, eval_opts)
        labels.append(f"{tr['traj_id']} (MSE {mse:.2e})")
        print(f"{tr['traj_id']}: prediction MSE {mse:.3e}")
        for d, ax in enumerate(axes):
            for t, Y in pieces:
                ax.plot(t, Y[:, d], color=colour, lw=2.0, zorder=2)
            ax.plot(tr['obs_times'], tr['Y_obs'][:, d], ls="none", marker="o", ms=6, color=colour, mec="white", mew=1.0,
                    zorder=3)
            for t in tr['feed_times']:
                ax.axvline(t, color=colour, lw=1.0, alpha=0.45, zorder=1)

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
             Line2D([], [], ls="none", marker="o", ms=6, color=MUTED, label="test set (true states)")]
    if any(len(tr['feed_times']) for tr in trajs):
        marks.append(Line2D([], [], ls="none", marker="|", ms=11, mew=1.0, color=MUTED, label=f"{jump_name} (state jump)"))
    marks_y, names_y, top = (0.955, 0.915, 0.985) if stacked else (0.955, 0.92, 0.96)
    fig.legend(handles=marks, loc="upper center", bbox_to_anchor=(0.5, marks_y), ncol=len(marks),
               frameon=False, fontsize=9, labelcolor=INK, handlelength=1.6, columnspacing=1.4)
    names = [Line2D([], [], color=c, lw=2.0, marker="o", ms=5, mec="white", mew=0.8, label=l) for l, c in zip(labels, COLOURS)]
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
    parser.add_argument("--results_path", type=Path, required=True, help="Results .json written by run_single.py.")
    parser.add_argument("--trajs", nargs="+", required=True,
                        help=f"Test-set trajectories to predict and plot, e.g. 0 3 7 (at most {len(COLOURS)}).")
    parser.add_argument("--test_data_path", type=Path, default=None,
                        help="Test CSV (default: the one recorded in the results file).")
    parser.add_argument("--save", nargs="?", const=True, default=None, metavar="PATH",
                        help="Save the figure instead of showing it; without PATH, a PNG next to the results file.")
    args = parser.parse_args()

    results = load_results(args.results_path)
    run, config = results["run"], results["config"]
    benchmark = get_benchmark(config["benchmark"])
    node = TrainedNODE(run["trained_params"], config["settings"]["jump_state_idx"])
    test_csv = args.test_data_path or Path(config["test_data_path"])
    ids = list(dict.fromkeys(t.replace("Batch_", "") for t in args.trajs))  # '5' and 'Batch_5' both -> '5'; drop repeats
    trajs = benchmark.load_trajectories(str(test_csv), ids)

    out_path = None
    if args.save is not None:
        out_path = (args.results_path.with_name(f"{args.results_path.stem}_predictions_trajs_{'_'.join(ids)}.png")
                    if args.save is True else Path(args.save))
    print(f"Results: {args.results_path} | test set: {test_csv}")
    title = f"{args.results_path.stem}  ·  {run['label']} model"
    plot_predictions(node, trajs, benchmark.state_vars, apply_jumps=run["jumps_in_rollout"], eval_opts=run["eval_opts"],
                     jump_name=benchmark.jump_name, title=title, out_path=out_path)
    if out_path is None:
        plt.show()
