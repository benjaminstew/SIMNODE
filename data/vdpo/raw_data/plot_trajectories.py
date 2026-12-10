"""Plot one or several overlaid trajectories from a CSV written by vdpo_generate.py, one panel per state (u, v).

Observations are drawn as markers, one colour per trajectory. The thin curve through them is a cubic spline
fitted to the observations: a guide for the eye, not the true trajectory (it follows any noise in the
observations, and with few observations per oscillation it can misplace the peaks). It is fitted separately
between state jumps (kicks) and broken there, because a smooth curve across a jump would hide the
discontinuity; a piece with two observations is a straight line and one with a single observation has no curve.
Vertical lines mark each trajectory's state jumps (kicks) in its own colour.

Examples (from this folder; a --csv that is not found is also looked for next to this script):
    python plot_trajectories.py --csv vdpo_train_state_20trajs_15obs_5events_0.2noise.csv           # Batch_0
    python plot_trajectories.py --csv vdpo_train_state_20trajs_15obs_5events_0.2noise.csv --trajs 0 4 12
    python plot_trajectories.py --csv vdpo_train_state_20trajs_15obs_5events_0.2noise.csv --trajs 0 4 --save
"""
import argparse
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import pandas as pd
from scipy.interpolate import CubicSpline

STATE_COLS = ["u", "v"]
# one colour per trajectory, in this fixed order (colour-blind-safe for neighbours in the list)
COLOURS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, MUTED, GRID = "#0b0b0b", "#6b6a66", "#e1e0d9"


def plot_trajectories(df: pd.DataFrame, trajs: list | None = None, title: str | None = None, out_path=None):
    """
    Overlay trajectories from a vdpo_generate.py DataFrame.

    Args:
        df: the CSV written by vdpo_generate.py, as a DataFrame
        trajs: trajectories to plot, as ints (5) or CSV labels ('Batch_5'); default: the first one in the file
        title: figure title
        out_path: if given, the figure is saved here

    Returns:
        The matplotlib Figure.
    """
    if trajs is None:
        trajs = [df["Batch"].iloc[0]]
    names = [t if isinstance(t, str) and not t.isdigit() else f"Batch_{t}" for t in trajs]
    names = list(dict.fromkeys(names))  # drop repeats, keep order
    if len(names) > len(COLOURS):
        raise ValueError(f"At most {len(COLOURS)} trajectories can be told apart by colour; got {len(names)}.")

    fig, axes = plt.subplots(len(STATE_COLS), 1, figsize=(9.0, 5.6), sharex=True)
    has_kick = False
    for name, colour in zip(names, COLOURS):
        b = df[df["Batch"] == name].sort_values("Time")
        if b.empty:
            raise ValueError(f"No rows for trajectory {name!r}.")
        obs = b[b[STATE_COLS[0]].notna()]
        kick_times = b.loc[b["Kick"].notna(), "Time"].to_numpy() if "Kick" in b else np.empty(0)
        has_kick = has_kick or len(kick_times) > 0

        # Pieces between state jumps. An observation exactly at a jump time is the pre-jump value,
        # so it belongs to the piece that ends there.
        edges = np.concatenate([[-np.inf], kick_times, [np.inf]])
        pieces = [obs[(obs["Time"] > lo) & (obs["Time"] <= hi)] for lo, hi in zip(edges[:-1], edges[1:])]
        for ax, col in zip(axes, STATE_COLS):
            for piece in pieces:
                t, y = piece["Time"].to_numpy(), piece[col].to_numpy()
                if len(t) >= 2:  # CubicSpline gives a line through 2 points and a parabola through 3
                    t_fine = np.linspace(t[0], t[-1], 200)
                    ax.plot(t_fine, CubicSpline(t, y)(t_fine), color=colour, lw=1.2, alpha=0.55, zorder=2)
            ax.plot(obs["Time"], obs[col], ls="none", marker="o", ms=6, color=colour, mec="white", mew=1.0,
                    zorder=3, label=name)
            for t in kick_times:
                ax.axvline(t, color=colour, lw=1.0, alpha=0.45, zorder=1)

    for ax, col in zip(axes, STATE_COLS):
        ax.set_ylabel(col, color=INK, rotation=0, labelpad=12, fontsize=12)
        ax.grid(True, axis="y", color=GRID, lw=0.8)  # no vertical grid: vertical lines are events
        ax.set_axisbelow(True)
        ax.tick_params(colors=MUTED, length=0)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID)
    axes[-1].set_xlabel("Time", color=INK)

    # legend: trajectory colours (only needed for two or more), then what the curve and the vertical lines mean
    handles = []
    if len(names) > 1:
        handles += [Line2D([], [], ls="none", marker="o", ms=6, color=c, label=n) for n, c in zip(names, COLOURS)]
    handles.append(Line2D([], [], color=MUTED, lw=1.2, label="cubic spline through the observations"))
    if has_kick:
        handles.append(Line2D([], [], ls="none", marker="|", ms=11, mew=1.0, color=MUTED, label="state jump"))
    if handles:
        fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.955), ncol=min(len(handles), 5),
                   frameon=False, fontsize=9, labelcolor=INK, handlelength=1.6, columnspacing=1.4)
    if title is None:
        title = names[0] if len(names) == 1 else f"{len(names)} trajectories"
    fig.suptitle(title, color=INK, fontsize=11, x=0.5, y=0.985)
    fig.tight_layout(rect=(0, 0, 1, 0.93 if handles else 0.97))
    if out_path is not None:
        fig.savefig(out_path, dpi=200)
        print(f"Saved -> {out_path}")
    return fig


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--csv", required=True, help="CSV written by vdpo_generate.py.")
    parser.add_argument("--trajs", nargs="*", default=None,
                        help=f"Trajectories to overlay, e.g. 0 4 Batch_12 (default: the first; at most {len(COLOURS)}).")
    parser.add_argument("--save", nargs="?", const=True, default=None, metavar="PATH",
                        help="Save the figure instead of showing it; without PATH, a PNG next to the CSV.")
    args = parser.parse_args()

    csv = Path(args.csv)
    if not csv.exists():
        csv = Path(__file__).parent / args.csv
    df = pd.read_csv(csv)
    ids = [t.replace("Batch_", "") for t in (args.trajs or [df["Batch"].iloc[0]])]  # '5' and 'Batch_5' both -> '5'
    out_path = None
    if args.save is not None:
        out_path = csv.with_name(f"{csv.stem}_trajs_{'_'.join(ids)}.png") if args.save is True else Path(args.save)
    title = csv.name if len(ids) > 1 else f"{csv.name}  ·  Batch_{ids[0]}"
    plot_trajectories(df, ids, title=title, out_path=out_path)
    if out_path is None:
        plt.show()
