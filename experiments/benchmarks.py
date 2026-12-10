"""
What the experiment scripts need to know about each benchmark. Everything else about a benchmark (its system, its
data generator, its CSVs) lives in its own folder under data/.

    benchmark = get_benchmark('vdpo')
    trajs = benchmark.load_trajectories(csv_path)  # list of trajectory dicts: the form run_training() takes

A trajectory dict has 'traj_id' (label), 'obs_times' (n,), 'Y_obs' (n, D), and its known state jumps in 'feed_times' (K,)
and 'feed_amounts' (K,) (both empty for a trajectory without jumps).
"""
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from data.fedbatch_reactor import fedbatch_loader
from data.vdpo import vdpo_loader

@dataclass(frozen=True)
class Benchmark:
    name: str
    load_trajectories: Callable   # load_trajectories(csv_path, traj_ids=None) -> list of trajectory dicts
    results_dir: Path             # the benchmark's results folder (e.g. for the solver logs of its runs)
    state_vars: tuple             # state names, in the column order of Y_obs
    jump_state_idx: int           # the state that a known state jump is added to
    jump_name: str                # what a state jump is called in this benchmark (messages, plot legends)
    state_bounds: tuple           # default (lower, upper) bounds on the collocation states
    min_colloc_nodes: int         # default node rule (see knotting.num_colloc_nodes): nodes every phase gets ...
    colloc_node_density: float    # ... plus this many per unit time of the phase

BENCHMARKS = {
    'vdpo': Benchmark(
        name='vdpo',
        load_trajectories=vdpo_loader.load_vdpo_trajectories,
        results_dir=Path(vdpo_loader.__file__).resolve().parent / 'results',
        state_vars=tuple(vdpo_loader.STATE_VARS),
        jump_state_idx=vdpo_loader.JUMP_STATE_IDX,
        jump_name='kick', # used for plot legends only 
        state_bounds=(-10.0, 10.0),
        min_colloc_nodes=4,
        colloc_node_density=10.0,
    ),
    'fedbatch': Benchmark(
        name='fedbatch',
        load_trajectories=fedbatch_loader.load_feed_trajectories,
        results_dir=Path(fedbatch_loader.__file__).resolve().parent / 'results',
        state_vars=tuple(fedbatch_loader.STATE_VARS),
        jump_state_idx=fedbatch_loader.STATE_VARS.index('G'),  # a bolus is added to the glucose concentration
        jump_name='bolus',
        state_bounds=(-5.0, 50.0),
        min_colloc_nodes=4,
        colloc_node_density=20.0,
    ),
}

def get_benchmark(name: str) -> Benchmark:
    if name not in BENCHMARKS:
        raise ValueError(f"Unknown benchmark {name!r}; choose from {sorted(BENCHMARKS)}.")
    return BENCHMARKS[name]
