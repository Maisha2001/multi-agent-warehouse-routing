# Traffic recovery and reward ablations

Each column uses the same 40 development workloads and 720 offered jobs. The full-reward control comes from the saved constant-load trials. The three reward ablations used the same initialization seeds, stage boundaries, action sampler, and 294,912 robot decisions per training run. Supervisory comparisons use the original full-reward weights without further learning.

| Controller or training reward | Seed 23 | Seed 41 | Seed 67 |
| --- | ---: | ---: | ---: |
| Local actor, full reward | 410 | 427 | 429 |
| Remove the pickup bonus | 403 | 468 | 481 |
| Remove distance progress | 83 | 155 | 71 |
| Reward deliveries alone | 33 | 39 | 28 |
| Full actor with motion constraints | 405 | 428 | 416 |
| Full actor with constraints and stall recovery | 514 | 541 | 530 |
| Reservation planner alone | 674 | 674 | 674 |

The three seeds all lost deliveries when distance progress was removed. Removing the pickup bonus produced mixed results. These differences describe the given training budget and development maps.

## What happens in a traffic jam

The supervisor accepts at most one move into each empty cell. Priority rotates each tick. This conservative rule blocks following another robot into a cell it is about to vacate. A second option tracks the best graph distance each working robot has achieved for its current pickup or delivery. Eight ticks without a new best distance trigger four ticks of centralized reservation planning for the fleet. Monitoring starts over after that intervention. The supervisor sees current positions and active targets. Sampled actor proposals continue throughout recovery to preserve the sampling protocol.

Constraints alone intercepted 10,557 moves into occupied cells and 1,255 competing destinations. All constrained proposals sent to the simulator were accepted. Across 120 model/workload combinations, recovery triggered 487 times and completed 25 whole queues, compared with two for constraints alone. Recovery still left 377 jobs waiting, 68 assigned for pickup and 130 in transit at the horizon. All 2,160 offered jobs are accounted for. A temporarily long detour can trigger recovery, and the fallback cannot guarantee progress in every layout. Zero realized collisions here is a property of the simulated motion rules.

## Replay

```sh
python -m warehouse.interventions verify results/motion-reward-v1
python -m warehouse.interventions train local-ablation
```

The second command trains nine new CPU models and reuses the three published full-reward controls. Each supervised episode records intervention counts, remaining job states and a trajectory fingerprint. [Episode results](../results/motion-reward-v1/comparison.json)
