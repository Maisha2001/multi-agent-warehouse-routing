# Does gradually increasing warehouse load improve routing?

The two training schedules each averaged **422 deliveries out of 720 jobs** across three paired training seeds. At seed 41 the curriculum delivered 11 additional jobs. At the other two seeds it delivered 1 and 10 fewer. The reservation planner delivered 674 jobs on the same 40 development workloads.

| Training seed | Constant load | Gradually increasing load | Difference |
| ---: | ---: | ---: | ---: |
| 23 | 410 | 409 | −1 |
| 41 | 427 | 438 | +11 |
| 67 | 429 | 419 | −10 |

The constant-load policies finished 0, 2 and 2 entire workloads respectively. The curriculum policies finished 1, 0 and 0. The reservation planner finished 22 of 40. All six learned policies encountered rejected moves. The simulator prevented shared cells and head-on swaps in every recorded trajectory. Three training seeds and two development maps limit what this experiment can say about other warehouses.

## Protocol

Each training run used the same shared actor-critic, reward, four robots and six environments. Each of three stages ran for 128 updates. That gives each policy 294,912 robot decisions. In the constant-load condition, jobs arrived every 3 ticks on average throughout training. The curriculum used average intervals of 9, 6 and 3 ticks. Individual gaps were sampled uniformly from 1 to twice the current mean minus 1. Both conditions reset the simulated workloads and stopped return bootstrapping at the same two stage boundaries. Paired runs used the same initial weights and random seed streams. Job arrival times and resulting trajectories naturally differed.

All final scores use the same 40 development workloads as the classical planners, including both two- and four-robot fleets. A trial samples actions with a fixed seed per workload. The two classical planners can see the full map and fleet. Each learned actor sees its local patch, relative target and job phase. We scored the last update of each run without selecting the best checkpoint.

## Learning curves

Jobs delivered on eight fixed development workloads (144 jobs offered, scenario seeds 0 and 1 at each layout/load combination):

| Condition | Training seed | Initial | Update 128 | Update 256 | Update 384 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Constant | 23 | 2 | 36 | 74 | 89 |
| Curriculum | 23 | 2 | 37 | 80 | 92 |
| Constant | 41 | 1 | 46 | 83 | 88 |
| Curriculum | 41 | 1 | 42 | 72 | 97 |
| Constant | 67 | 3 | 36 | 71 | 99 |
| Curriculum | 67 | 3 | 33 | 66 | 82 |

## Reproduce

From the repository root, install `requirements-policy.txt`. Replay the published checkpoints or train all six policies in a new directory:

```sh
python -m warehouse.curriculum verify results/arrival-curriculum-v1
python -m warehouse.curriculum train local-curriculum
```

The comparison records per-episode outcomes and workload fingerprints, plus trace fingerprints at each learning-curve checkpoint. Each trial directory includes its model weights and training curve. [Comparison and episode results](../results/arrival-curriculum-v1/comparison.json)
