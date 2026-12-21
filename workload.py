"""Made-up tasks in the style of a machine learning cluster: many small, shared ones, few big ones."""

import numpy as np

from packfleet import Task

#        cpu, GB, gpu, how common
KINDS = [
    (4, 16, 0, 12), (16, 64, 0, 5),
    (2, 8, 0.1, 8), (4, 16, 0.2, 8), (4, 24, 0.25, 6), (6, 24, 0.3, 5),
    (6, 32, 0.5, 14), (8, 48, 0.6, 5), (8, 64, 0.8, 4),
    (8, 64, 1, 22), (12, 96, 1, 5), (16, 128, 2, 4), (32, 256, 4, 1.5), (64, 512, 8, 0.5),
]  # fmt: skip

# Three times as many shares of a GPU.
SHARED = [(c, m, g, w * (3 if 0 < g < 1 else 1)) for c, m, g, w in KINDS]
# Tasks with the same GPU and very different CPU, so that some machines run out of cores first.
UNEVEN = [
    (2, 8, 0, 10), (24, 64, 0, 6),
    (2, 8, 0.25, 10), (20, 64, 0.25, 8), (4, 16, 0.5, 12), (24, 96, 0.5, 8),
    (4, 32, 1, 18), (24, 128, 1, 10), (8, 64, 2, 4), (16, 128, 4, 2), (32, 256, 8, 0.6),
]  # fmt: skip


def typical(kinds=KINDS):
    return [(Task(c, m, g), weight) for c, m, g, weight in kinds]


def arrivals(gpus, seed=0, kinds=KINDS):
    """Tasks in random order until they ask for this many GPUs in total."""
    rng = np.random.default_rng(seed)
    tasks = [task for task, _ in typical(kinds)]
    weights = np.array([k[3] for k in kinds], dtype=float)
    chosen, total = [], 0.0
    while total < gpus:
        chosen.append(tasks[rng.choice(len(tasks), p=weights / weights.sum())])
        total += chosen[-1].gpu
    return chosen
