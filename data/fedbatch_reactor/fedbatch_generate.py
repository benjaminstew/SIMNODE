"""
Generate a training CSV and a test CSV of fed-batch bioreactor trajectories with time-triggered state jumps
(glucose boluses). The two sets are made with the same settings, except that measurement noise (--noise,
--noise_floor) is added to the training observations only: the test set is noise-free, so predictions are scored
against the true trajectories.

    python -m data.fedbatch_reactor.fedbatch_generate --discon state --noise 0.01 --noise_floor 0.05   # 60 noisy train + 40 noise-free test
    python -m data.fedbatch_reactor.fedbatch_generate --discon state --num_events 4 --num_obs 15 --num_train 20 --num_test 10

writes, into data/fedbatch_reactor/raw_data/,
    fedbatch_train_{discon}_{num_train}trajs_{num_obs}obs_{num_events}events_{noise}noise_{noise_floor}floor[_noclip].csv
    fedbatch_test_{discon}_{num_test}trajs_{num_obs}obs_{num_events}events_0.0noise_0.0floor.csv

Measurement noise has two parts, as for a real instrument: an error proportional to the reading and a fixed floor
that remains when the reading is near zero. A state with true value y is observed as y + sd(y) e, e ~ N(0, 1), with
    sd(y) = sqrt( (noise_floor * typical range of that state)^2 + (noise * y)^2 )
(typical ranges: FedBatchSim.X_range). A noisy observation that comes out negative is then set to zero, as an
instrument reports a concentration: y_obs = max(0, y + sd(y) e). This biases observations of a state near zero
slightly upwards; --no_clip keeps the negative values instead (unbiased) and adds '_noclip' to the file name.

Each trajectory starts from a Latin-hypercube initial state (G, O and X vary; see X_min, X_max) and is observed
at --num_obs uniform times on the fixed window [0, 1]. It gets its own random event list: --num_events times
drawn uniformly on the window, subject to a minimum spacing between consecutive events of
--min_gap_frac x (window length / num_events) (default 0.5, i.e. half the average spacing; the first and last
event may still fall close to the ends of the window). --discon says what an event is:
    state:     a state jump: a bolus that adds an amount of glucose drawn uniformly from --feed_amount_range to G
    none:      no events (a batch run without feeding)
Every trajectory is a separate random draw of its initial state, events and noise. The training and test sets
use separate random streams from the same --seed, so the test set does not depend on --num_train or the noise.

CSV rows, per trajectory (Batch = 'Batch_<i>'):
  - observation rows: Time and the states Scale, G, O, X, Xd, P, L, CO2 (G_Feed = NaN); in the
    training file each state except Scale carries the measurement noise described above
  - event rows: Time and G_Feed (the bolus amount added to G); states NaN.
    An observation exactly at an event time is the pre-event state.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.integrate import odeint
from scipy.stats.qmc import LatinHypercube

END_TIME = 1.0  # every trajectory is observed on the fixed (normalised) window [0, END_TIME]


class FedBatchSim:
    """
    Fed-batch bioreactor simulation using piecewise integration between feed events.

    Uses the same kinetics as BioreactorSim. Glucose is fed at known times as a bolus: a true discrete
    addition to G between integration segments (no sigmoid smoothing).
    """

    X_names: list = ["Scale", "G", "O", "X", "Xd", "P", "L", "CO2"] # ignore scale as a parameter; generally it would be a representation of how process will change across scales
    X_min: np.ndarray = np.array([0.5, 2, 10, 2, 0, 0, 0, 5]) # these are the minimum values for initial conditions
    X_max: np.ndarray = np.array([0.5, 6, 20, 10, 0, 0, 0, 5]) # these are max for initial conditions - to be adjusted based on the kinetics
    G_IDX: int = 1  # the state a bolus is added to
    # Typical range (max - min over one run) of each state, used to size the noise floor. Rounded medians over
    # 150 simulated runs with 5 boluses each; Scale is constant, so it gets no noise.
    X_range: np.ndarray = np.array([0.0, 4.5, 9.0, 15.0, 7.0, 5.0, 0.6, 2.0])

    def ode(self, X: np.ndarray, t: float) -> np.ndarray:
        """
        Rate laws for the cell metabolism model (same as BioreactorSim).

        Args:
            X: state vector [Scale, G, O, X, Xd, P, L, CO2]
            t: current time

        Returns:
            Derivative vector dX/dt
        """
        scale, G, O, X_v, Xd, P, L, CO2 = X

        p = {
            "q_G_max": 0.08,
            "q_GL_max": 100,
            "q_GL1": 5,
            "K_iG": 5,
            "K_s": 1.0,
            "q_O_max": 1,
            "K_O": 1,
            "K_iX": 5,
            "mu_max": 200,
            "K_iCO2": 0.5,
            "K_iO": 5,
            "k_l": 0.01,
            "k_Gd": 0.05,
            "q_P_max": 100,
            "Y_L_G": 1,
            "q_L_max": 10,
            "K_L": 5,
            "K_CO2": 5,
            "K_iL": 2.5,
            "Y_CO2_G": 0.2,
            "Y_CO2_L": 0.2,
            "C_star": 100,
        }

        k_L_a = 0.02 + 0.06 * (1 - 1 / (1 + 1 * np.exp(-(10 * (scale - 0.5)))))
        k_d = 1 / (1 + np.exp(-(100 * (k_L_a - 0.05))))

        q_GL = p["q_GL_max"] / (p["q_GL1"] + L)
        q_G = q_GL * p["q_G_max"] * G / (p["K_s"] + G)
        q_O = p["q_O_max"] * O / (p["K_O"] + O)
        q_L = p["q_L_max"] * L / (p["K_L"] + L)

        mu = (
            p["mu_max"]
            * G
            / (p["K_s"] + G)
            * O
            / (p["K_O"] + O)
            * CO2
            / (p["K_CO2"] + CO2)
            / (
                (1 + (CO2 / (5 * p["K_iCO2"])))
                * (1 + (G / p["K_iG"]))
                * (1 + (O / p["K_iO"]))
                * (1 + X_v / (5 * p["K_iX"]))
            )
        )

        r_via_to_death = k_d * X_v
        r_death_to_lys = p["k_l"] * Xd
        r_growth = mu * X_v

        MT_O = k_L_a * (p["C_star"] - O)
        r_o_cons = q_O * X_v
        r_g_cons = q_G * X_v
        r_L_cons = q_L * X_v

        dScale_dt = 0
        dG_dt = -r_g_cons
        dO_dt = MT_O - r_o_cons
        dX_dt = r_growth - r_via_to_death
        dXd_dt = r_via_to_death - r_death_to_lys
        dL_dt = p["Y_L_G"] * r_g_cons - r_L_cons
        dCO2_dt = (
            p["Y_CO2_G"] * r_g_cons
            + p["Y_CO2_L"] * r_L_cons
            - 2 * CO2 / (p["K_CO2"] + CO2)
        )

        Q_pmax = 10 * X_v / (X_v + Xd + 1e-10) + L / (L + G + 1e-10)
        dP_dt = (Q_pmax / (10 + P) + r_L_cons) / (1 + (Xd / 2.5) ** 2)

        return np.array(
            [dScale_dt, dG_dt, dO_dt, dX_dt, dXd_dt, dP_dt, dL_dt, dCO2_dt]
        )

    def integrate(self, x0, t_obs, event_times=(), feed_amounts=(), rtol=1e-8, atol=1e-10) -> np.ndarray:
        """
        Piecewise integration of one trajectory, restarting at every event.

        Args:
            x0: initial state vector at t_obs[0]
            t_obs: observation times, ascending
            event_times: event times, ascending, inside [t_obs[0], t_obs[-1]]
            feed_amounts: glucose added to G at each event

        Returns:
            States at t_obs, shape (len(t_obs), n_species), clipped at 0. A state at exactly an event time is the
            pre-event value.
        """
        t_obs = np.asarray(t_obs, float)
        X = np.full((len(t_obs), len(x0)), np.nan)
        state, t0 = np.asarray(x0, float).copy(), t_obs[0]
        for k, t1 in enumerate([*event_times, t_obs[-1]]):
            todo = np.isnan(X[:, 0]) & (t_obs <= t1)  # filled in order, so event times keep the pre-event value
            t_seg = np.unique(np.concatenate([[t0], t_obs[todo], [t1]]))
            sol = np.clip(odeint(self.ode, state, t_seg, rtol=rtol, atol=atol), 0, None)
            X[todo] = sol[np.searchsorted(t_seg, t_obs[todo])]
            state, t0 = sol[-1].copy(), t1
            if k < len(event_times):
                state[self.G_IDX] += feed_amounts[k]
        return X


def random_events(num_events, feed_amount_range, min_gap_frac, rng):
    """One trajectory's random event list. Returns (event_times, amounts): amounts[k] is the bolus added to G at
    event k. Consecutive event times are at least min_gap_frac * END_TIME / num_events apart."""
    if num_events == 0:
        return np.empty(0), np.empty(0)
    # Uniform over all event lists that respect the minimum gap: draw sorted times on the window shortened by
    # the total of the gaps, then push the k-th time later by k gaps.
    min_gap = min_gap_frac * END_TIME / num_events
    times = np.sort(rng.uniform(0.0, END_TIME - (num_events - 1) * min_gap, num_events)) + min_gap * np.arange(num_events)
    amounts = rng.uniform(*feed_amount_range, num_events)
    rng.uniform(size=num_events)  # unused draw: keeps the random stream, so a seed gives the same trajectories as the datasets made so far
    return times, amounts


def make_dataset(sim, num_trajs, t_obs, num_events, feed_amount_range, min_gap_frac, noise, noise_floor, clip, rng):
    # Latin-hypercube initial states (the same sampling as BioreactorSim); states with X_min == X_max are fixed
    lhs = LatinHypercube(d=len(sim.X_names), scramble=True, strength=1, optimization="random-cd", seed=rng).random(n=num_trajs)
    initial_states = lhs * (sim.X_max - sim.X_min) + sim.X_min

    frames = []
    for i, x0 in enumerate(initial_states):
        event_times, amounts = random_events(num_events, feed_amount_range, min_gap_frac, rng)
        X = sim.integrate(x0, t_obs, event_times, amounts)
        noise_sd = np.sqrt((noise_floor * sim.X_range) ** 2 + (noise * X) ** 2)  # floor + proportional part
        noise_sd[:, 0] = 0.0  # Scale is a constant setting, not a measurement
        X = X + noise_sd * rng.standard_normal(X.shape)
        if clip:  # a negative noisy observation is reported as zero
            X = np.clip(X, 0, None)

        name = f"Batch_{i}"
        rows = [pd.DataFrame({"Batch": name, "Time": t_obs, **dict(zip(sim.X_names, X.T)), "G_Feed": np.nan})]
        if len(event_times):
            rows.append(pd.DataFrame({"Batch": name, "Time": event_times, **{c: np.nan for c in sim.X_names},
                                      "G_Feed": amounts}))
        frames.append(pd.concat(rows).sort_values("Time", kind="stable"))  # stable: observation before event
    return pd.concat(frames, ignore_index=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--discon", required=True, choices=["none", "state"],
                   help="Kind of discontinuity in each trajectory: state jumps (boluses), or none.")
    p.add_argument("--num_events", type=int, default=3,
                   help="Discontinuities per trajectory, at random times in the window (ignored for 'none').")
    p.add_argument("--min_gap_frac", type=float, default=0.5,
                   help="Minimum spacing between consecutive discontinuities, as a fraction (0 to 1) of the average "
                        f"spacing {END_TIME:g} / num_events. 0 = no minimum.")
    p.add_argument("--num_obs", type=int, default=30,
                   help=f"Observations per trajectory, at uniform times on [0, {END_TIME:g}].")
    p.add_argument("--noise", type=float, default=0.0,
                   help="Proportional part of the Gaussian measurement noise on the observed states of the TRAINING "
                        "set: std as a fraction of each value (0.05 = 5%%). The test set is always noise-free.")
    p.add_argument("--noise_floor", type=float, default=0.0,
                   help="Fixed part of the measurement noise on the TRAINING set: std as a fraction of each state's "
                        "typical range (0.01 = 1%%). It is what remains when a state is near zero.")
    p.add_argument("--no_clip", action="store_true",
                   help="Keep noisy observations that come out negative. By default they are set to zero.")
    p.add_argument("--num_train", type=int, default=60, help="Trajectories in the (noisy) training set.")
    p.add_argument("--num_test", type=int, default=40, help="Trajectories in the (noise-free) test set.")
    p.add_argument("--feed_amount_range", type=float, nargs=2, default=[0.5, 2.0], metavar=("LOW", "HIGH"),
                   help="State jumps: glucose added to G by each bolus, drawn uniformly from [LOW, HIGH].")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    if a.num_train < 0 or a.num_test < 0 or a.num_train + a.num_test == 0:
        p.error("--num_train and --num_test must be non-negative and not both zero.")
    if a.num_obs < 2:
        p.error("--num_obs must be at least 2.")
    if not 0 <= a.min_gap_frac <= 1:
        p.error("--min_gap_frac must be between 0 and 1.")
    if a.noise < 0 or a.noise_floor < 0:
        p.error("--noise and --noise_floor must be non-negative.")
    if min(a.feed_amount_range) < 0:
        p.error("--feed_amount_range must be non-negative.")
    if a.discon == "none":
        a.num_events = 0
    elif a.num_events < 1:
        p.error(f"--discon {a.discon} needs --num_events of at least 1.")

    sim = FedBatchSim()
    t_obs = np.linspace(0.0, END_TIME, a.num_obs)
    out_dir = Path(__file__).parent / "raw_data"
    out_dir.mkdir(exist_ok=True)
    # (split, trajectories, noise, noise floor, stream): each split has its own random stream derived from the seed
    for split, n, noise, floor, stream in [("train", a.num_train, a.noise, a.noise_floor, 0),
                                           ("test", a.num_test, 0.0, 0.0, 1)]:
        if n == 0:  # e.g. --num_test 0 writes a training file only
            continue
        rng = np.random.default_rng([a.seed, stream])
        df = make_dataset(sim, n, t_obs, a.num_events, a.feed_amount_range, a.min_gap_frac, noise, floor, not a.no_clip, rng)
        unclipped = "_noclip" if a.no_clip and split == "train" else ""
        out = out_dir / (f"fedbatch_{split}_{a.discon}_{n}trajs_{a.num_obs}obs_{a.num_events}events_"
                         f"{noise}noise_{floor}floor{unclipped}.csv")
        df.to_csv(out, index=False)
        print(f"Saved {n} {split} trajectories ({len(df)} rows, noise {noise:g} proportional + {floor:g} floor) -> {out}")


if __name__ == "__main__":
    main()
