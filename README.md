# packfleet

[![tests](https://github.com/solomonriaz/packfleet/actions/workflows/tests.yml/badge.svg)](https://github.com/solomonriaz/packfleet/actions/workflows/tests.yml)

Half a free GPU here and a third there add up to a lot, and none of it can run the next job. This project compares five rules for placing jobs on shared GPUs. No rule wins everywhere. With equal machines, plain "first fit" handed out 98% of the GPUs. With mixed machines, matching the shape of the job to the machine won by up to 9 points.

```python
from packfleet import Cluster, FragmentationAware, Task, fill

usual = [(Task(cpu=8, memory=64, gpu=1), 3), (Task(cpu=4, memory=16, gpu=0.5), 1)]
cluster = Cluster(machines=2)
history = fill(cluster, [Task(4, 16, 0.5), Task(8, 64, 1)], FragmentationAware(usual))
print(history[-1].placed)  # 1.5
```

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/results-dark.svg">
  <img src="assets/results-light.svg" alt="First fit wins on equal machines, alignment on mixed ones. spread 88.7% equal machines, 78.6% mixed machines; first fit 97.9% equal machines, 80.4% mixed machines; best fit 97.9% equal machines, 80.1% mixed machines; alignment 89.3% equal machines, 83.5% mixed machines; fragmentation 94.9% equal machines, 79.9% mixed machines">
</picture>

## Inspired by Alibaba Cloud

The paper [Beware of Fragmentation](https://www.usenix.org/conference/atc23/presentation/weng) (Weng et al., USENIX ATC 2023) comes from researchers at HKUST and Alibaba. It measures how much of a machine's free GPU a typical job could not use, and places each job where that number grows the least. I found that a very clear way to think about waste, so I built it and compared it with simpler rules.

This is an independent project. It is not affiliated with Alibaba.

## The five rules

| Rule | Picks |
|---|---|
| spread | the emptiest machine |
| first fit | the first machine with room |
| best fit | the fullest machine with room |
| alignment | the machine whose free resources look most like the job |
| fragmentation | the machine, and the GPU in it, where unusable GPU grows the least, as in the paper |

## Results

From `results.json`, written by `python benchmark.py`. 100 machines, mean of 8 runs. Jobs arrive in random order until they ask for as many GPUs as there are. The number is the share of GPUs that was handed out by then.

| Machines | Jobs | spread | first fit | best fit | alignment | fragmentation |
|---|---|---|---|---|---|---|
| equal | usual | 88.7% | **97.9%** | **97.9%** | 89.3% | 94.9% |
| equal | many small shares | 89.0% | **94.0%** | **94.0%** | 90.7% | 92.6% |
| equal | uneven CPU | 79.2% | 76.4% | 76.3% | **80.7%** | 76.8% |
| mixed | usual | 78.6% | 80.4% | 80.1% | **83.5%** | 79.9% |
| mixed | many small shares | 76.5% | 77.6% | 77.1% | **82.1%** | 77.2% |
| mixed | uneven CPU | 80.2% | 80.7% | 78.6% | **89.3%** | 80.4% |

The rule from the paper never came first here. With equal machines and the usual jobs, it refused 2.9 jobs per run that need all 8 GPUs of a machine, and first fit refused 0.4. These jobs are rare, so the rule gives little weight to keeping whole machines free for them.

I was surprised by this, so I compared my code with the [authors' simulator](https://github.com/hkust-adsl/kubernetes-scheduler-simulator). The measure is the same. They also use it to choose the GPU inside a machine, which I had missed and then added. It changed the numbers by 0.1 points at most.

This does not contradict the paper. The authors used real jobs and machines from Alibaba, and I used jobs that I made up. It does show that the best rule depends on the jobs, so it is worth testing with your own.

## Run it

```
git clone https://github.com/solomonriaz/packfleet
cd packfleet
pip install -e ".[dev]"
pytest
python benchmark.py
```

## Limitations

- The jobs are invented. Alibaba has published real traces, and this project does not read them.
- Jobs never finish. The test fills an empty cluster once.
- Jobs that need several machines at the same time are not covered.
- A GPU share is a single number. Real GPUs also have memory that has to fit.

## License

MIT, for the code in this repository.
