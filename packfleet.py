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

    def after(self, task: Task, machines: np.ndarray, which: np.ndarray | None = None) -> np.ndarray:  # fmt: skip
        """The free GPU shares of these machines if each of them took the task. A share goes to the
        GPU named in `which`, or else to the fullest one that has room, so that whole GPUs stay
        whole."""
        gpu = self.gpu[machines].copy()
        if task.gpu >= 1:
            whole = gpu > 1 - EPS
            gpu[whole & (np.cumsum(whole, axis=1) <= task.gpu)] = 0
        elif task.gpu > 0:
            if which is None:
                which = np.where(gpu >= task.gpu - EPS, gpu, np.inf).argmin(axis=1)
            gpu[np.arange(len(gpu)), which] -= task.gpu
        return np.maximum(gpu, 0)

    def place(self, task: Task, machine: int, which: int | None = None) -> None:
        if not self.fits(task)[machine]:
            raise ValueError(f"machine {machine} has no room for {task}")
        if which is not None and self.gpu[machine, which] < task.gpu - EPS:
            raise ValueError(f"GPU {which} of machine {machine} has no room for {task}")
        chosen = None if which is None else np.array([which])
        self.gpu[machine] = self.after(task, np.array([machine]), chosen)[0]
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
        before = self.fragmentation(cluster.free[machines], cluster.gpu[machines])
        after = self._after(cluster, task, machines).min(axis=1)
        # Rounding, so that equal machines tie and the fullest one wins.
        return np.round(after - before, 6) + 1e-7 * best_fit(cluster, task, machines)

    def _after(self, cluster: Cluster, task: Task, machines: np.ndarray) -> np.ndarray:
        """Fragmentation after placing the task: one row per machine, one column per choice."""
        free = cluster.free[machines] - (task.cpu, task.memory)
        if not 0 < task.gpu < 1:
            return self.fragmentation(free, cluster.after(task, machines))[:, None]
        columns = []
        for which in range(cluster.gpu.shape[1]):
            room = cluster.gpu[machines, which] >= task.gpu - EPS
            gpu = cluster.after(task, machines, np.full(len(machines), which))
            columns.append(np.where(room, self.fragmentation(free, gpu), np.inf))
        return np.stack(columns, axis=1)

    def gpu_for(self, cluster: Cluster, task: Task, machine: int) -> int | None:
        """The paper's authors also pick the GPU inside the machine by fragmentation."""
        if not 0 < task.gpu < 1:
            return None
        return int(self._after(cluster, task, np.array([machine]))[0].round(6).argmin())


@dataclass
class Result:
    asked: float = 0  # GPUs of all tasks so far
    placed: float = 0
    turned_away: int = 0
    turned_away_whole: int = 0  # of these, tasks that wanted every GPU of a machine


def fill(cluster: Cluster, tasks: list[Task], policy: Policy) -> list[Result]:
    """Places tasks one by one as they arrive. Returns the totals after every task."""
    history, now = [], Result()
    for task in tasks:
        machines = np.flatnonzero(cluster.fits(task))
        now = Result(now.asked + task.gpu, now.placed, now.turned_away, now.turned_away_whole)
        if len(machines):
            machine = int(machines[policy(cluster, task, machines).argmin()])
            choose = getattr(policy, "gpu_for", None)
            cluster.place(task, machine, choose(cluster, task, machine) if choose else None)
            now.placed += task.gpu
        else:
            now.turned_away += 1
            now.turned_away_whole += task.gpu == cluster.gpu.shape[1]
        history.append(now)
    return history
