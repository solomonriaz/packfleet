import numpy as np
import pytest

from packfleet import (
    Cluster,
    FragmentationAware,
    Task,
    alignment,
    best_fit,
    fill,
    first_fit,
    spread,
)
from workload import arrivals, typical

POLICIES = [first_fit, best_fit, spread, alignment, FragmentationAware(typical())]


@pytest.mark.parametrize("policy", POLICIES)
def test_nothing_is_ever_overbooked(policy):
    """Checks every step against a ledger kept apart from the cluster's own arithmetic."""
    cluster, tasks = Cluster(6), arrivals(60, seed=1)
    used = [[0.0, 0.0, 0.0] for _ in range(6)]
    for task in tasks:
        machines = np.flatnonzero(cluster.fits(task))
        if not len(machines):
            continue
        before = cluster.gpu.copy()
        machine = int(machines[policy(cluster, task, machines).argmin()])
        cluster.place(task, machine)
        change = before - cluster.gpu
        assert change.sum() == pytest.approx(task.gpu) and change[machine].sum() == pytest.approx(
            task.gpu
        )
        touched = np.flatnonzero(change[machine] > 1e-9)
        assert len(touched) == (0 if task.gpu == 0 else max(1, int(task.gpu)))
        for i, amount in enumerate((task.cpu, task.memory, task.gpu)):
            used[machine][i] += amount
        assert used[machine][0] <= 96 + 1e-6 and used[machine][1] <= 768 + 1e-6
        assert (cluster.gpu >= 0).all() and used[machine][2] <= 8 + 1e-6


def test_shares_go_to_the_fullest_gpu_that_has_room():
    cluster = Cluster(1, gpus=3)
    cluster.gpu[0] = [1, 0.5, 0.2]
    cluster.place(Task(1, 1, 0.3), 0)
    assert cluster.gpu[0] == pytest.approx([1, 0.2, 0.2])
    cluster.place(Task(1, 1, 1), 0)
    assert cluster.gpu[0] == pytest.approx([0, 0.2, 0.2])
    with pytest.raises(ValueError, match="no room"):
        cluster.place(Task(1, 1, 0.3), 0)


def test_fragmentation_by_hand():
    half_and_whole = FragmentationAware([(Task(1, 1, 0.5), 1), (Task(1, 1, 1), 3)])
    gpu = np.array([[1, 0.4], [0.5, 0.5]])
    roomy, no_cpu = np.full((2, 2), 9.0), np.zeros((2, 2))
    # First machine: 0.4 is no use to either task. Second: fine for halves, all lost on wholes.
    assert half_and_whole.fragmentation(roomy, gpu) == pytest.approx([0.4, 0.75])
    assert half_and_whole.fragmentation(no_cpu, gpu) == pytest.approx([1.4, 1.0])


def test_it_does_not_break_a_whole_gpu_for_a_small_task():
    cluster = Cluster(2, gpus=1)
    cluster.gpu[1] = 0.5
    policy = FragmentationAware([(Task(1, 1, 1), 1), (Task(1, 1, 0.5), 1)])
    fill(cluster, [Task(1, 1, 0.5)], policy)
    assert cluster.gpu.ravel() == pytest.approx([1, 0])


def test_the_gpu_inside_a_machine_is_chosen_by_fragmentation_too():
    """Two GPUs with 0.6 and 0.9 free, and typical tasks of 0.6. A task of 0.3 on the tight one
    would leave 0.3 that nobody can use. On the other it leaves 0.6."""
    policy = FragmentationAware([(Task(1, 1, 0.6), 1)])
    cluster = Cluster(1, gpus=2)
    cluster.gpu[0] = [0.6, 0.9]
    fill(cluster, [Task(1, 1, 0.3)], policy)
    assert cluster.gpu[0] == pytest.approx([0.6, 0.6])
    cluster.gpu[0] = [0.6, 0.9]
    fill(cluster, [Task(1, 1, 0.3)], best_fit)
    assert cluster.gpu[0] == pytest.approx([0.3, 0.9])
    with pytest.raises(ValueError, match="GPU 0"):
        cluster.place(Task(1, 1, 0.5), 0, which=0)


def test_tasks_that_make_no_sense():
    for bad in [(1, 1, 1.5), (-1, 1, 0)]:
        with pytest.raises(ValueError):
            Task(*bad)
