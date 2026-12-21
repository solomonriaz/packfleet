"""How much of a cluster can be handed out before the leftovers are useless? Writes results.json."""

import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from statistics import mean

import numpy as np

from packfleet import Cluster, FragmentationAware, alignment, best_fit, fill, first_fit, spread
from workload import KINDS, SHARED, UNEVEN, arrivals, typical

MACHINES, SEEDS = 100, 8
WORKLOADS = {"usual": KINDS, "many small shares": SHARED, "uneven CPU": UNEVEN}
POLICIES = {
    "spread": spread,
    "first fit": first_fit,
    "best fit": best_fit,
    "alignment": alignment,
    "fragmentation": None,  # is told how common each kind of task is
}


def mixed_cluster(seed):
    """Machines with 1, 2, 4 or 8 GPUs and different amounts of everything else."""
    rng = np.random.default_rng(1000 + seed)
    cluster = Cluster(MACHINES)
    gpus = rng.choice([1, 2, 4, 8], size=MACHINES, p=[0.2, 0.25, 0.25, 0.3])
    cluster.gpu[np.arange(8) >= gpus[:, None]] = 0
    cluster.free[:, 0] = rng.choice([32, 64, 96, 128], size=MACHINES)
    cluster.free[:, 1] = rng.choice([256, 512, 768], size=MACHINES)
    return cluster


def run(case):
    name, workload, machines, seed = case
    kinds = WORKLOADS[workload]
    policy = POLICIES[name] or FragmentationAware(typical(kinds))
    cluster = mixed_cluster(seed) if machines == "mixed" else Cluster(MACHINES)
    gpus = cluster.gpu.sum()
    history = fill(cluster, arrivals(1.1 * gpus, seed, kinds), policy)
    first = next((h for h in history if h.turned_away), history[-1])
    full = next(h for h in history if h.asked >= gpus)  # everything would fit, in a perfect world
    return float(first.placed / gpus), float(full.placed / gpus), full.turned_away_whole


if __name__ == "__main__":
    results = []
    with ProcessPoolExecutor() as pool:
        for machines, workload, name in product(("equal", "mixed"), WORKLOADS, POLICIES):
            runs = list(pool.map(run, [(name, workload, machines, seed) for seed in range(SEEDS)]))
            first, full, whole = (round(float(mean(column)), 4) for column in zip(*runs))
            results.append({"machines": machines, "workload": workload, "policy": name, "at_first_refusal": first, "asked_100%": full, "refused_8_gpu_jobs": whole})  # fmt: skip
            print(results[-1])
    with open("results.json", "w") as file:
        json.dump(results, file, indent=2)
