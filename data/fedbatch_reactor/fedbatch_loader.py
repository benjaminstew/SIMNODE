"""
Loader for fed-batch trajectories with bolus feeds. The phase structure that a knotted (multi-phase)
collocation model is built from these trajectories is in src/models/simultaneous/knotting.py.

Each fed-batch run is one trajectory. The CSV labels it in its 'Batch' column ('Batch_<i>'); that
label is kept as the trajectory's 'traj_id' entry.

fedbatch_generate.py writes a noisy training file and a noise-free test file into raw_data/; load each
with load_feed_trajectories(). A CSV interleaves two kinds of row per trajectory:
  - observation rows: Time + state columns filled, G_Feed NaN
  - event rows:       Time + G_Feed (a bolus: state jump in G) filled, state columns NaN
The loader also works for CSVs without the G_Feed column, in which case a trajectory has no events.

Conventions (match FedBatchSim.integrate and the phases built in knotting.py):
  - A state observed exactly at a feed time is the PRE-feed value x^- (that is what the simulator
    records).
  - The jump at a feed time is x^+ = x^- + a e_G, i.e. the feed amount is added to the glucose
    concentration only; every other state is continuous.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.models.simultaneous.knotting import build_knotted_trajectories, summarise_phases

STATE_VARS = ['G', 'O', 'X', 'Xd', 'P', 'L', 'CO2']  # Scale is constant and not learned


def load_feed_trajectories(
    source: str | Path | pd.DataFrame,
    traj_ids: list[int | str] | None = None,
    state_vars: list[str] = STATE_VARS,
) -> list[dict]:
    """
    Read a CSV written by fedbatch_generate.py (or its DataFrame) into one dict per trajectory.

    Args:
        source: path to the CSV, or the DataFrame itself
        traj_ids: trajectories to load, as ints (85) or their CSV labels ('Batch_85'); default: all, in file order
        state_vars: state columns to keep, in this order

    Returns:
        list of dicts, one per trajectory, each with
            'traj_id':      the trajectory's label in the CSV, e.g. 'Batch_85'
            'obs_times':    (n,) observation times, ascending
            'Y_obs':        (n, D) observed states at those times
            'feed_times':   (K,) bolus (state-jump) times, ascending (K = 0 if the file has none)
            'feed_amounts': (K,) glucose added to G at each of them

    The 'feed_*' entries are the ones knotting.py reads: every bolus becomes a (hard) knot of the knotted model.
    """
    df = source if isinstance(source, pd.DataFrame) else pd.read_csv(source)
    if traj_ids is None:
        names = list(dict.fromkeys(df['Batch']))  # unique, in file order
    else:
        # accept 85, '85' or 'Batch_85'
        names = [i if isinstance(i, str) and not i.isdigit() else f"Batch_{i}" for i in traj_ids]
    has_feed = 'G_Feed' in df.columns

    trajs = []
    for name in names:
        rows = df[df['Batch'] == name].sort_values('Time')
        if rows.empty:
            raise ValueError(f"No rows for trajectory {name!r}.")
        obs = rows[rows[state_vars[0]].notna()]
        feeds = rows[rows['G_Feed'].notna()] if has_feed else rows.iloc[0:0]
        obs_times = obs['Time'].to_numpy(dtype=float)
        trajs.append({
            'traj_id': name,
            'obs_times': obs_times,
            'Y_obs': obs[state_vars].to_numpy(dtype=float),
            'feed_times': feeds['Time'].to_numpy(dtype=float) if has_feed else np.empty(0),
            'feed_amounts': feeds['G_Feed'].to_numpy(dtype=float) if has_feed else np.empty(0),
        })
    return trajs


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--csv', required=True)
    parser.add_argument('--trajs', '--batches', dest='trajs', nargs='*', default=None,
                        help="Trajectories to load, e.g. 85 3 Batch_7 (default: all). --batches is kept as an alias.")
    parser.add_argument('--min_colloc_nodes', type=int, default=3, help="Collocation nodes every phase gets (see knotting.py).")
    parser.add_argument('--colloc_node_density', type=float, default=0.0, help="Extra collocation nodes per unit time of a phase.")
    args = parser.parse_args()
    trajs = load_feed_trajectories(args.csv, args.trajs)
    knotted_trajs = build_knotted_trajectories(trajs, args.min_colloc_nodes, args.colloc_node_density)
    print(summarise_phases(knotted_trajs))
    print(f"{len(trajs)} trajectories, {sum(len(tr['phases']) for tr in knotted_trajs)} phases")
