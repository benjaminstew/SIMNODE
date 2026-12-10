"""
Helpers shared by the experiment scripts (the satellites of training.py): choosing train/test trajectories, deriving
seeds, saving and loading results, and rebuilding a trained network from a results file.
"""
import json
from pathlib import Path

import numpy as np

from src.models.simultaneous.node_pyomo_mono_knotting import KnottedNODEPyomo


# ------------------------------ which trajectories, which seed ------------------------------- #

def traj_number(traj_id) -> int:
    """The number in a trajectory's label: 'Batch_12' -> 12."""
    return int(str(traj_id).split('_')[-1])

def choose_trajs(all_names: list, num: int | None, seed: int) -> list:
    """Random subset of trajectory names, in file order (all of them if num is None or >= len)."""
    if num is None or num >= len(all_names):
        return list(all_names)
    rng = np.random.default_rng(seed)
    return [all_names[i] for i in sorted(rng.choice(len(all_names), size=num, replace=False))]

def compute_test_traj_ids(all_traj_ids, split_seed, num_test):
    """Held-out test ids, drawn ONCE from split_seed => identical for every T and every repeat."""
    test_perm = np.random.default_rng(split_seed).permutation(all_traj_ids)
    return sorted(int(x) for x in test_perm[:num_test])

def compute_train_traj_ids(all_traj_ids, test_traj_ids, split_seed, repeat_index, num_train):
    """Training ids: permute the non-test pool with a per-repeat seed (independent of T) and take the
    first num_train. => nested across T within a repeat; a different subset ordering across repeats.
    Deliberately NOT sorted: the random permutation order is kept so that the ADMM's contiguous
    partition into blocks is random per repeat and (nearly) nested across T within a repeat."""
    pool = [tid for tid in all_traj_ids if tid not in set(test_traj_ids)]
    train_perm = np.random.default_rng((split_seed, repeat_index)).permutation(pool)
    return [int(x) for x in train_perm[:num_train]]

def compute_model_init_seed(split_seed, repeat_index):
    """One well-mixed integer per (split_seed, repeat_index), independent of T. Shared by every method
    so all of them start from the same initialisation within a repeat."""
    return int(np.random.SeedSequence((split_seed, repeat_index)).generate_state(1)[0])

# ------------------------------ results files ------------------------------- #

def save_results(path, results: dict) -> None:
    """Write a results dict as JSON (parent folders are created)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(results, f, indent=2)


def load_results(path) -> dict:
    with open(path) as f:
        return json.load(f)


def write_ipopt_log_markdown(ipopt_log_path, md_path, title: str, details: dict) -> None:
    """Save the plain-text log that IPOPT wrote to ipopt_log_path (its 'output_file' option) as a Markdown file:
    a title, one line per entry of details, then the log in a code block (parent folders are created)."""
    ipopt_log_path, md_path = Path(ipopt_log_path), Path(md_path)
    log = ipopt_log_path.read_text().strip("\n") if ipopt_log_path.exists() else ""
    lines = [f"# {title}", ""]
    lines += [f"- **{key}:** {value}" for key, value in details.items()]
    lines += ["", "## IPOPT output", "", "```text", log or "(IPOPT wrote no log: the solve did not start)", "```", ""]
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text("\n".join(lines))


# ------------------------------ trained network ------------------------------- #

class TrainedNODE(KnottedNODEPyomo):
    """A trained network alone, rebuilt from saved weights ('trained_params' of a result): no NLP is built.
    It only serves get_predicted_trajectory(), the collocation models' own rollout: piecewise when given knot
    times and amounts, a single continuous solve without them."""
    def __init__(self, trained_params: dict, jump_state_idx: int):
        self.Ws = [np.asarray(W, dtype=float) for W in trained_params["Ws"]]
        self.bs = [np.asarray(b, dtype=float) for b in trained_params["bs"]]
        self.state_dim, self.jump_state_idx = self.Ws[0].shape[0], jump_state_idx

    def convert_weights(self):
        return self.Ws

    def convert_biases(self):
        return self.bs
