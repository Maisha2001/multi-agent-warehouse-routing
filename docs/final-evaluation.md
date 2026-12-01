# Release evaluation

The reservation planner delivered **1,376 of 1,536 offered jobs** across 64 held-out scenarios. The three local policies delivered 809–890 jobs. Giving each policy access to centralized recovery raised the range to 1,049–1,092. The planner and the recovery system can use the full map and all robot positions. Each unassisted policy receives only local observations and its target offset.

| Controller | Delivered / 1,536 | Jobs per 100 ticks | Finished queues / 64 | Mean makespan for finished queues (ticks) | Episodes with a stall | Rejected moves |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Reservation planner | 1,376 | 12.85 | 31 | 153.84 | 1 | 0 |
| Local policy, seed 23 | 809 | 7.02 | 0 | — | 5 | 9,397 |
| Local policy, seed 41 | 890 | 7.73 | 1 | 180 | 2 | 9,521 |
| Local policy, seed 67 | 848 | 7.36 | 0 | — | 3 | 9,255 |
| With recovery, seed 23 | 1,049 | 9.12 | 2 | 168 | 0 | 0 |
| With recovery, seed 41 | 1,092 | 9.49 | 1 | 171 | 0 | 0 |
| With recovery, seed 67 | 1,076 | 9.34 | 2 | 179 | 0 | 0 |

All 448 trajectories passed the one-cell motion, walkable-cell, shared-cell and head-on-swap checks. Rejected moves count proposals blocked by the simulator. A stall is eight consecutive ticks with work outstanding and no movement, pickup or delivery. Robots can keep moving without finishing the queue. Makespan averages cover completed queues only. Throughput includes all elapsed ticks and all unfinished queues.

## What changed at evaluation

Two original layouts, **Cut-through** and **Columns**, and two new job generators were held out from fitting, development, transfer validation and the demo. **Shift** reverses the direction of traffic halfway through the job list. **Exchange** releases pairs of jobs together with opposite routes. Each of the four scenario seeds was crossed with both layouts, both generators, two loads, and an intact fleet or a 24-tick outage of the last robot. Each scenario offers 24 jobs and ends at completion or tick 180.

Moderate load uses three robots and a mean job gap of four ticks. Dense load uses five robots and a mean gap of two ticks. The planner delivered 611 of 768 moderate-load jobs and 765 of 768 dense-load jobs. Fleet size and arrival rate change together, so these figures cannot isolate the effect of either. The planner delivered 706 of 768 jobs with an intact fleet and 670 with the outage. Each comparison uses the same starting positions and job schedule across controllers and outage conditions.

The protocol fixes the three previously trained constant-load checkpoints, controller settings, workloads, hashes and metrics before scoring. Episode records include all job balances, scenario and trajectory fingerprints, and breakdowns by layout, generator, load and outage. The results cover two simulated maps, four workload seeds and one outage pattern. Physical robots would also need sensing, continuous motion and hardware validation. [Frozen protocol](../protocols/final-v1.json) · [Episode records and results](../results/final-v1.json)

## Reproduce the benchmark

From the repository root, use Python 3.13 and a new virtual environment. Install the CPU inference dependencies and repeat the complete release evaluation:

```sh
python -m pip install -r requirements.txt
python -m warehouse.final reproduce results/final-v1.json
```

The command checks source and model hashes, reruns every scenario and compares the full report, including each trajectory fingerprint. For a quick check of saved results use `python -m warehouse.final audit results/final-v1.json`. The initial score took 13.35 seconds on one Windows CPU process tree with one BLAS thread. Peak sampled process-tree memory was about 48 MiB. This timing includes interpreter startup and writing the report. Hardware and numerical libraries can affect replay time and sampled actions.

To run the training-related tests as well, install `requirements-policy.txt` and use `python -m unittest discover -s tests -v`. The optional local experiment record stores the 35 aggregate metrics, report, protocol and three checkpoints:

```sh
python -m pip install mlflow-skinny==3.4.0
python -m warehouse.track ../warehouse-tracking
```
