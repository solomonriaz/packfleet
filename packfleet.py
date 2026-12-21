"""Schedule tasks that use whole GPUs or parts of one, so that what is left over stays useful.

Half a free GPU here and a third there add up to a lot, and none of it can run the next task. The
paper by Weng et al. ("Beware of Fragmentation", USENIX ATC 2023) measures how much of a machine's
free GPU a typical task could not use, and places every task where that amount grows the least.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

EPS = 1e-9


@dataclass(frozen=True)
class Task:
    cpu: float  # cores
    memory: float  # GB
    gpu: float  # 0, a share below 1, or a whole number of GPUs

    def __post_init__(self) -> None:
        if min(self.cpu, self.memory, self.gpu) < 0 or (self.gpu > 1 and self.gpu != int(self.gpu)):
            raise ValueError(f"cannot place {self}")


class Cluster:
    def __init__(self, machines: int, cpu: float = 96, memory: float = 768, gpus: int = 8) -> None:
        self.size = np.array([cpu, memory], dtype=float)
        self.free = np.tile(self.size, (machines, 1))  # [machine, cpu or memory]
        self.gpu = np.ones((machines, gpus))  # free share of every GPU

    def fits(self, task: Task) -> np.ndarray:
        """Which machines have room."""
        room = (self.free[:, 0] >= task.cpu - EPS) & (self.free[:, 1] >= task.memory - EPS)
        if task.gpu >= 1:
            return room & ((self.gpu > 1 - EPS).sum(axis=1) >= task.gpu)
        return room & (self.gpu.max(axis=1) >= task.gpu - EPS)

    def after(self, task: Task, machines: np.ndarray) -> np.ndarray:
        """The free GPU shares of these machines if each of them took the task. Shares go to the
        fullest GPU that still has room, so that whole GPUs stay whole."""
        gpu = self.gpu[machines].copy()
        if task.gpu >= 1:
            whole = gpu > 1 - EPS
            gpu[whole & (np.cumsum(whole, axis=1) <= task.gpu)] = 0
        elif task.gpu > 0:
            tight = np.where(gpu >= task.gpu - EPS, gpu, np.inf).argmin(axis=1)
            gpu[np.arange(len(gpu)), tight] -= task.gpu
        return np.maximum(gpu, 0)

    def place(self, task: Task, machine: int) -> None:
        if not self.fits(task)[machine]:
            raise ValueError(f"machine {machine} has no room for {task}")
        self.gpu[machine] = self.after(task, np.array([machine]))[0]
        self.free[machine] -= (task.cpu, task.memory)


Policy = Callable[[Cluster, Task, np.ndarray], np.ndarray]  # a cost for every machine that fits


def first_fit(cluster: Cluster, task: Task, machines: np.ndarray) -> np.ndarray:
    return machines.astype(float)


def spread(cluster: Cluster, task: Task, machines: np.ndarray) -> np.ndarray:
    """The emptiest machine, which is what many schedulers do by default."""
    return -_free_share(cluster, machines)


def best_fit(cluster: Cluster, task: Task, machines: np.ndarray) -> np.ndarray:
    """The fullest machine."""
    return _free_share(cluster, machines)


def _free_share(cluster: Cluster, machines: np.ndarray) -> np.ndarray:
    return (cluster.free[machines] / cluster.size).sum(axis=1) + cluster.gpu[machines].mean(axis=1)


def alignment(cluster: Cluster, task: Task, machines: np.ndarray) -> np.ndarray:
    """The machine whose free resources look most like the task (dot product, as in Tetris)."""
    want = np.array([task.cpu, task.memory]) / cluster.size
    free = cluster.free[machines] / cluster.size
    gpu = cluster.gpu[machines].mean(axis=1) * task.gpu / cluster.gpu.shape[1]
    return -(free @ want + gpu)


class FragmentationAware:
    """The machine where unusable GPU grows the least. Needs to know what tasks usually look like."""

    def __init__(self, typical: list[tuple[Task, float]]) -> None:
        self.tasks = [task for task, _ in typical]
        weights = np.array([weight for _, weight in typical], dtype=float)
        self.weights = weights / weights.sum()

    def fragmentation(self, free: np.ndarray, gpu: np.ndarray) -> np.ndarray:
        """GPUs per machine that a typical task could not use, on average over the tasks."""
        total = gpu.sum(axis=1)
        lost = np.zeros(len(gpu))
        for task, weight in zip(self.tasks, self.weights):
            room = (free[:, 0] >= task.cpu - EPS) & (free[:, 1] >= task.memory - EPS)
            if task.gpu == 0:  # has no use for a GPU, so all of it is lost on this task
                lost += weight * total
                continue
            share = min(task.gpu, 1)
            usable = gpu >= share - EPS
            room &= usable.sum(axis=1) >= max(task.gpu, 1)
            lost += weight * np.where(room, (gpu * ~usable).sum(axis=1), total)
        return lost

    def __call__(self, cluster: Cluster, task: Task, machines: np.ndarray) -> np.ndarray:
        free = cluster.free[machines]
        before = self.fragmentation(free, cluster.gpu[machines])
        after = self.fragmentation(free - (task.cpu, task.memory), cluster.after(task, machines))
        # Rounding, so that equal machines tie and the fullest one wins.
        return np.round(after - before, 6) + 1e-7 * best_fit(cluster, task, machines)


@dataclass
class Result:
    asked: float = 0  # GPUs of all tasks so far
    placed: float = 0
    turned_away: int = 0


def fill(cluster: Cluster, tasks: list[Task], policy: Policy) -> list[Result]:
    """Places tasks one by one as they arrive. Returns the totals after every task."""
    history, now = [], Result()
    for task in tasks:
        machines = np.flatnonzero(cluster.fits(task))
        now = Result(now.asked + task.gpu, now.placed, now.turned_away)
        if len(machines):
            cluster.place(task, int(machines[policy(cluster, task, machines).argmin()]))
            now.placed += task.gpu
        else:
            now.turned_away += 1
        history.append(now)
    return history
