"""
Generate a training CSV and a test CSV of VDPO trajectories with time-triggered state jumps (see
vdpo_system.py). The two sets are made with the same settings, except that --noise is added to the training
observations only: the test set is noise-free, so predictions are scored against the true trajectories.

Each trajectory starts from a random state in [-1.5, 1.5]^2 and is observed at --num_obs uniform times on the
fixed window [0, 30]. It gets its own random event list: --num_events times drawn uniformly on the window,
subject to a minimum spacing between consecutive events of --min_gap_frac x (window length / num_events)
(default 0.5, i.e. half the average spacing; the first and last event may still fall close to the ends of the
window). --discon says what an event is:
    state:     a state jump: a kick in v drawn uniformly from --kick_range
    none:      no events (the continuous VDPO)
Every trajectory is a separate random draw of its initial state, events and noise. The training and test sets
use separate random streams from the same --seed, so the test set does not depend on --num_train or --noise.

--observe_jumps adds, in both sets, one observation 0.05 after each event (if still inside the window), unless a
uniform observation already lies within 0.01 of the event. --num_obs still counts the uniform observations only, so
trajectories then differ in their number of observations. Everything else is unchanged: the files are the ones
written without the flag, plus the extra observation rows.

CSV rows, per trajectory (Batch = 'Batch_<i>'):
  - observation rows: Time, u, v (Kick = NaN); in the training file, Gaussian noise of std --noise
    is added to u and v
  - event rows: Time and Kick (the jump a_k in v); u = v = NaN.
    An observation exactly at an event time is the pre-event state.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from data.vdpo.vdpo_system import VDPO

END_TIME = 30.0  # every trajectory is observed on the fixed window [0, END_TIME]
JUMP_OBS_DELAY = 0.05  # --observe_jumps: an extra observation this long after each event ...
JUMP_OBS_TOL = 0.01    # ... unless a uniform observation already lies within this of the event


def random_system(vdpo, num_events, kick_range, min_gap_frac, rng):
    """Build one trajectory's system. Returns (system, event_times, kicks): kicks[k] is the jump in v at event k.
    Consecutive event times are at least min_gap_frac * END_TIME / num_events apart."""
    if num_events == 0:
        return vdpo.base(), np.empty(0), np.empty(0)
    # Uniform over all event lists that respect the minimum gap: draw sorted times on the window shortened by
    # the total of the gaps, then push the k-th time later by k gaps.
    min_gap = min_gap_frac * END_TIME / num_events
    times = np.sort(rng.uniform(0.0, END_TIME - (num_events - 1) * min_gap, num_events)) + min_gap * np.arange(num_events)
    kicks = rng.uniform(*kick_range, num_events)
    rng.uniform(size=num_events)  # unused draw: keeps the random stream, so a seed gives the same trajectories as the datasets made so far
    return vdpo.time_triggered_state_jump(times, kicks), times, kicks


def make_dataset(vdpo, num_trajs, t_obs, num_events, kick_range, min_gap_frac, noise, rng, observe_jumps=False):
    rng_extra = rng.spawn(1)[0]  # noise of the --observe_jumps observations: its own stream, so rng's draws do not shift
    frames = []
    for i in range(num_trajs):
        system, event_times, kicks = random_system(vdpo, num_events, kick_range, min_gap_frac, rng)
        y0 = rng.uniform(-1.5, 1.5, size=2)
        t = t_obs
        if observe_jumps:
            lone = np.abs(event_times[:, None] - t_obs).min(axis=1) > JUMP_OBS_TOL  # events with no observation nearby
            t = np.union1d(t_obs, event_times[lone] + JUMP_OBS_DELAY)  # sorted, without duplicates
            t = t[t <= END_TIME]
        Y, _ = vdpo.simulate(system, y0, t)
        extra = ~np.isin(t, t_obs)
        Y[~extra] += noise * rng.standard_normal((len(t_obs), 2))
        Y[extra] += noise * rng_extra.standard_normal((extra.sum(), 2))

        name = f"Batch_{i}"
        rows = [pd.DataFrame({"Batch": name, "Time": t, "u": Y[:, 0], "v": Y[:, 1], "Kick": np.nan})]
        if len(event_times):
            rows.append(pd.DataFrame({"Batch": name, "Time": event_times, "u": np.nan, "v": np.nan, "Kick": kicks}))
        frames.append(pd.concat(rows).sort_values("Time", kind="stable"))  # stable: observation before event
    return pd.concat(frames, ignore_index=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--discon", required=True, choices=["none", "state"],
                   help="Kind of discontinuity in each trajectory: state jumps, or none.")
    p.add_argument("--num_events", type=int, default=3,
                   help="Discontinuities per trajectory, at random times in the window (ignored for 'none').")
    p.add_argument("--min_gap_frac", type=float, default=0.5,
                   help="Minimum spacing between consecutive discontinuities, as a fraction (0 to 1) of the average "
                        f"spacing {END_TIME:g} / num_events. 0 = no minimum.")
    p.add_argument("--num_obs", type=int, default=101,
                   help=f"Observations per trajectory, at uniform times on [0, {END_TIME:g}].")
    p.add_argument("--observe_jumps", action="store_true",
                   help=f"Add an observation {JUMP_OBS_DELAY:g} after each discontinuity, unless a uniform observation "
                        f"already lies within {JUMP_OBS_TOL:g} of it.")
    p.add_argument("--noise", type=float, default=0.0,
                   help="Std of the Gaussian measurement noise added to the observed u and v of the TRAINING set. "
                        "The test set is always noise-free.")
    p.add_argument("--num_train", type=int, default=60, help="Trajectories in the (noisy) training set.")
    p.add_argument("--num_test", type=int, default=40, help="Trajectories in the (noise-free) test set.")
    p.add_argument("--kick_range", type=float, nargs=2, default=[0.5, 2.0], metavar=("LOW", "HIGH"),
                   help="State jumps: kicks a_k in v drawn uniformly from [LOW, HIGH].")
    p.add_argument("--mu", type=float, default=1.0, help="Damping strength of the base VDPO.")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    if a.num_train < 0 or a.num_test < 0 or a.num_train + a.num_test == 0:
        p.error("--num_train and --num_test must be non-negative and not both zero.")
    if a.num_obs < 2:
        p.error("--num_obs must be at least 2.")
    if not 0 <= a.min_gap_frac <= 1:
        p.error("--min_gap_frac must be between 0 and 1.")
    if a.noise < 0:
        p.error("--noise must be non-negative.")
    if a.discon == "none":
        a.num_events = 0
    elif a.num_events < 1:
        p.error(f"--discon {a.discon} needs --num_events of at least 1.")

    vdpo = VDPO(mu=a.mu)
    t_obs = np.linspace(0.0, END_TIME, a.num_obs)
    out_dir = Path(__file__).parent / "raw_data"
    out_dir.mkdir(exist_ok=True)
    # (split, trajectories, noise, stream): each split has its own random stream derived from the seed
    for split, n, noise, stream in [("train", a.num_train, a.noise, 0), ("test", a.num_test, 0.0, 1)]:
        if n == 0:  # e.g. --num_test 0 writes a training file only
            continue
        rng = np.random.default_rng([a.seed, stream])
        df = make_dataset(vdpo, n, t_obs, a.num_events, a.kick_range, a.min_gap_frac, noise, rng, a.observe_jumps)
        out = out_dir / (f"vdpo_{split}_{a.discon}_{n}trajs_{a.num_obs}obs_{a.num_events}events_{noise}noise"
                         f"{'_jumpobs' if a.observe_jumps else ''}.csv")
        df.to_csv(out, index=False)
        print(f"Saved {n} {split} trajectories ({len(df)} rows, noise std {noise:g}) -> {out}")


if __name__ == "__main__":
    main()
