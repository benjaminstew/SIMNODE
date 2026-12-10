"""
Loader for the CSVs written by vdpo_generate.py, which writes a noisy training file and a noise-free test file.

    train_trajs = load_vdpo_trajectories(train_csv_path)  # one dict per trajectory
    test_trajs = load_vdpo_trajectories(test_csv_path)

These lists are what the core training script takes (experiments/training.py: run_training(method, train_trajs,
test_trajs, settings)). The knotted model does not read them directly: knotting.build_knotted_trajectories() turns
each into the dictionaries it is built from and scored on, which the core does for you.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.models.simultaneous.knotting import build_knotted_trajectories, summarise_phases

STATE_VARS = ['u', 'v']
JUMP_STATE_IDX = STATE_VARS.index('v')  # the state that a kick is added to


def load_vdpo_trajectories(source: str | Path | pd.DataFrame, traj_ids: list[int | str] | None = None) -> list[dict]:
    """
    Read a VDPO CSV (or its DataFrame) into one dict per trajectory.

    Args:
        source: path to the CSV, or the DataFrame itself
        traj_ids: trajectories to load, as ints (5) or their CSV labels ('Batch_5'); default: all, in file order

    Returns:
        list of dicts, one per trajectory, each with
            'traj_id':      the trajectory's label in the CSV's 'Batch' column, e.g. 'Batch_5'
            'obs_times':    (n,) observation times, ascending
            'Y_obs':        (n, 2) observed (u, v) at those times
            'feed_times':   (K,) state-jump (kick) times, ascending (K = 0 if the file has none)
            'feed_amounts': (K,) kick a_k added to v at each of them

    The 'feed_*' names are the ones knotting.py reads: every state jump becomes a (hard) knot of the knotted model.
    """
    df = source if isinstance(source, pd.DataFrame) else pd.read_csv(source)
    if traj_ids is None:
        names = list(dict.fromkeys(df['Batch']))  # unique, in file order
    else:
        # accept 5, '5' or 'Batch_5'
        names = [i if isinstance(i, str) and not i.isdigit() else f"Batch_{i}" for i in traj_ids]

    trajs = []
    for name in names:
        rows = df[df['Batch'] == name].sort_values('Time')
        if rows.empty:
            raise ValueError(f"No rows for trajectory {name!r}.")
        obs = rows[rows['u'].notna()]
        kicks = rows[rows['Kick'].notna()]
        trajs.append({
            'traj_id': name,
            'obs_times': obs['Time'].to_numpy(dtype=float),
            'Y_obs': obs[STATE_VARS].to_numpy(dtype=float),
            'feed_times': kicks['Time'].to_numpy(dtype=float),
            'feed_amounts': kicks['Kick'].to_numpy(dtype=float),
        })
    return trajs


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--csv', required=True)
    parser.add_argument('--trajs', '--batches', dest='trajs', nargs='*', default=None,
                        help="Trajectories to load, e.g. 5 3 Batch_7 (default: all). --batches is kept as an alias.")
    parser.add_argument('--min_colloc_nodes', type=int, default=3, help="Collocation nodes every phase gets (see knotting.py).")
    parser.add_argument('--colloc_node_density', type=float, default=0.0, help="Extra collocation nodes per unit time of a phase.")
    args = parser.parse_args()
    trajs = load_vdpo_trajectories(args.csv, args.trajs)
    knotted_trajs = build_knotted_trajectories(trajs, args.min_colloc_nodes, args.colloc_node_density)
    print(summarise_phases(knotted_trajs))
    print(f"{len(trajs)} trajectories, {sum(len(tr['phases']) for tr in knotted_trajs)} phases")
