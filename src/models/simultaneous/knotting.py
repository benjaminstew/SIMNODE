"""
Phase structure for pseudospectral (PS) knotting (Ross & Fahroo, JGCD 27(3), 2004). This module sits between the
benchmark data and the knotted collocation model (node_pyomo_mono_knotting.py): it splits each trajectory at its
known state-jump times into phases, chooses each phase's number of collocation nodes, and returns the list of
trajectory dictionaries that KnottedNODEPyomo is built from.

    train_trajs = load_vdpo_trajectories(train_csv_path)       # or any loader, see below
    knotted_trajs = build_knotted_trajectories(train_trajs, min_colloc_nodes=4, colloc_node_density=2.5, end_time=30.0)
    model = KnottedNODEPyomo(knotted_trajs, ...)

This module is benchmark agnostic. It reads only these entries of a loader's trajectory dict
(e.g. fedbatch_loader.load_feed_trajectories() or vdpo_loader.load_vdpo_trajectories()):
    'traj_id':      the trajectory's label
    'obs_times':    (n,) observation times, ascending
    'Y_obs':        (n, D) observed states at those times
    'feed_times':   (K,) state-jump times, ascending (K = 0 for a trajectory with no jumps)
    'feed_amounts': (K,) amount added to the jump state at each of them
Every state jump becomes a (hard) knot. The dictionaries returned here do not repeat the two lists: the knots are
held by the phases (each phase after the first starts at a knot, 't0', and carries its amount, 'jump').

Conventions:
  - Phase p of a trajectory with knot times tau_1 < ... < tau_K is the closed interval
    [tau_p, tau_{p+1}], with tau_0 = t_0 and tau_{K+1} = end_time. Phases overlap only at the knot times.
  - A state observed exactly at a knot time is the PRE-jump value x^-, so it belongs to the phase that
    ENDS there: obs t in phase p iff tau_p < t <= tau_{p+1} (phase 0 also takes t == t_0).
  - The jump at the knot tau_p is x^+ = x^- + a_p e_jump, i.e. the amount a_p is added to one state only
    (chosen by the model); every other state is continuous.
  - A phase of length dtau gets min_colloc_nodes + ceil(colloc_node_density * dtau) collocation nodes.
"""
from __future__ import annotations

import numpy as np


def num_colloc_nodes(length: float, min_colloc_nodes: int, colloc_node_density: float) -> int:
    """The node rule: collocation nodes of a phase of the given length, n_min + ceil(rho * length)."""
    # round() keeps a product that is an integer up to rounding error (e.g. 0.1 * 30) from gaining a node
    return int(min_colloc_nodes) + int(np.ceil(round(colloc_node_density * length, 9)))


def build_phases(obs_times: np.ndarray, knot_times: np.ndarray, knot_amounts: np.ndarray, end_time: float,
                 min_colloc_nodes: int, colloc_node_density: float, traj_id: str = '') -> list[dict]:
    """
    Split one trajectory at its knot times into its K+1 phases, in time order, and choose each phase's number of
    collocation nodes.

    Args:
        obs_times: (n,) observation times, ascending; the first phase starts at obs_times[0]
        knot_times: (K,) state-jump times, ascending, strictly inside (obs_times[0], end_time)
        knot_amounts: (K,) amount added to the jump state at each of them
        end_time: end of the last phase
        min_colloc_nodes, colloc_node_density: n_min and rho of the node rule (see build_knotted_trajectories())
        traj_id: the trajectory's label, for the error message

    Returns:
        list of K+1 dicts, one per phase, each with
            't0', 't1': phase interval [tau_p, tau_{p+1}]
            'jump':     amount added to the jump state at t0 (None for phase 0): x^+ = x^- + jump e_jump
            'obs_idx':  indices into obs_times of the observations in this phase
            'num_colloc_nodes': collocation nodes of this phase: n_min + ceil(rho * (t1 - t0))
    """
    if len(knot_times) and (knot_times[0] <= obs_times[0] or knot_times[-1] >= end_time):
        raise ValueError(f"{traj_id}: knot times must lie strictly inside (t0, end_time).")
    edges = np.concatenate([[obs_times[0]], knot_times, [end_time]])
    phases = []
    for p, (t0, t1) in enumerate(zip(edges[:-1], edges[1:])):
        in_phase = (obs_times > t0) & (obs_times <= t1)
        if p == 0:
            in_phase |= np.isclose(obs_times, t0)
        phases.append({
            't0': float(t0),
            't1': float(t1),
            'jump': float(knot_amounts[p - 1]) if p > 0 else None,
            'obs_idx': np.flatnonzero(in_phase),
            'num_colloc_nodes': num_colloc_nodes(t1 - t0, min_colloc_nodes, colloc_node_density),
        })
    return phases


def build_knotted_trajectories(trajs: list[dict], min_colloc_nodes: int, colloc_node_density: float,
                               end_time: float | None = None) -> list[dict]:
    """
    Turn a loader's trajectories into the input of KnottedNODEPyomo: each trajectory with its phases, each phase
    with its number of collocation nodes. Use it for the training set (the model is built from the result) and
    for any set passed to KnottedNODEPyomo.compute_prediction_mse(), which reads the same dictionaries.

    Args:
        trajs: list of trajectory dicts from a data loader (see the module docstring for the entries read)
        min_colloc_nodes: n_min, the nodes every phase gets whatever its length (at least 3)
        colloc_node_density: rho, the extra nodes per unit time: a phase of length dtau gets
            n_min + ceil(rho * dtau) nodes. 0 gives every phase the same n_min nodes.
        end_time: end of the time span of every trajectory (default: each trajectory's last observation time)

    Returns:
        list of dicts, one per trajectory, each with
            'Y_obs':     (n, D) observed states at obs_times
            'traj_id':   the trajectory's label
            'end_time':  end of the trajectory's time span
            'obs_times': (n,) observation times, ascending
            'phases':    list of the trajectory's K+1 phases, in time order: one dict per phase with its interval,
                         jump, observations and number of collocation nodes (see build_phases())
    """
    if int(min_colloc_nodes) != min_colloc_nodes or min_colloc_nodes < 3:
        raise ValueError(f"min_colloc_nodes must be an integer of at least 3; got {min_colloc_nodes}.")
    if colloc_node_density < 0:
        raise ValueError(f"colloc_node_density must be non-negative; got {colloc_node_density}.")
    knotted_trajs = []
    for i, tr in enumerate(trajs):
        traj_id = tr.get('traj_id', f"trajectory {i}")
        obs_times = np.asarray(tr['obs_times'], dtype=float)
        knot_times = np.asarray(tr['feed_times'], dtype=float)     # the loader's state jumps are the knots
        knot_amounts = np.asarray(tr['feed_amounts'], dtype=float)
        traj_end = float(obs_times[-1] if end_time is None else end_time)
        phases = build_phases(obs_times, knot_times, knot_amounts, traj_end, min_colloc_nodes, colloc_node_density, traj_id)
        knotted_trajs.append({
            'Y_obs': np.asarray(tr['Y_obs'], dtype=float),
            'traj_id': traj_id,
            'end_time': traj_end,
            'obs_times': obs_times,
            'phases': phases,
        })
    return knotted_trajs


def summarise_phases(knotted_trajs: list[dict]) -> str:
    """One line per trajectory: number of phases, then the length, observations and collocation nodes of each phase."""
    lines = []
    for tr in knotted_trajs:
        lens = ', '.join(f"{ph['t1'] - ph['t0']:.2f}" for ph in tr['phases'])
        nobs = ', '.join(str(len(ph['obs_idx'])) for ph in tr['phases'])
        nodes = ', '.join(str(ph['num_colloc_nodes']) for ph in tr['phases'])
        lines.append(f"{tr['traj_id']}: {len(tr['phases'])} phases | lengths {lens} | obs per phase {nobs} | "
                     f"nodes per phase {nodes}")
    return '\n'.join(lines)
