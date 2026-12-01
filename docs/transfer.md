# Routing on new layouts under load and outages

Across the 128 transfer scenarios, the reservation planner delivered **2,072 of 3,072 jobs**. Local actors delivered 983–999; adding centralized stall recovery raised that range to 1,383–1,527. The planner completed 24 whole workloads, while the actors alone completed none before the time limit.

| Controller | Jobs delivered | Complete queues / 128 | Jobs per 100 ticks | Rejected moves | Decision p95 (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| actor-23 | 991 | 0 | 4.84 | 33522 | 73.1 |
| actor-41 | 983 | 0 | 4.80 | 35356 | 72.5 |
| actor-67 | 999 | 0 | 4.88 | 34105 | 70.5 |
| recovery-23 | 1527 | 3 | 7.46 | 0 | 317.2 |
| recovery-41 | 1417 | 5 | 6.93 | 0 | 309.3 |
| recovery-67 | 1383 | 6 | 6.79 | 0 | 326.6 |
| reserved | 2072 | 24 | 10.53 | 0 | 357.6 |

## Paired conditions

Two original layouts, Islands and Switchback, were excluded from fitting. Waves releases four jobs together; Hub alternates inbound and outbound trips through a shared station. Light uses two robots and a mean job gap of five ticks. Crowded uses six robots and a mean gap of two. These conditions change fleet size and arrival rate together. Eight scenario seeds, 600–607, were crossed with all conditions. Each scenario offers 24 jobs and stops at completion or tick 160.

Every workload was run with an intact fleet and with robot 0 immobilized for ticks 48–67. The disabled robot occupies its cell, keeps its assigned job, and receives or services no work until recovery. Initial positions and job schedules match across controllers and outage pairs. The planner delivered 1,075 jobs with the intact fleet and 997 with the outage, out of 1,536 offered in each condition. Saved results include per-layout, generator, load and outage breakdowns. [Grouped results](../results/transfer-v1/summary.json)

We fixed the three constant-load checkpoints, controller rules, workload design and seeds before evaluation. Training used neither transfer map nor arrival generator. This benchmark covers two simulated facilities and one fixed outage pattern. The subsequent [release evaluation](final-evaluation.md) uses separate maps, job generators and seeds. [Frozen protocol](../protocols/transfer-v1.json)

## Timing and audit

The 896 episodes took 21.938 seconds on one local CPU process. Decision latency includes policy sampling and applicable supervision, and excludes the simulation step, job dispatch, file output and networking. Times describe this machine and workload mix. The trajectory audit checked walkable cells, one-step motion, unique occupancy, head-on swaps, job conservation and outage behavior. The saved-result audit checks hashes, pairings, coverage, accounting and aggregates.

```sh
python -m warehouse.transfer audit results/transfer-v1
```

To reproduce on another machine at the frozen source revision, use `python -m warehouse.transfer run local-transfer` with a new output path. Latencies will differ. [Episode records](../results/transfer-v1/episodes.json) · [Timing profile](../results/transfer-v1/profile.json)
