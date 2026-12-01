# Multi-Agent Warehouse Routing

A small warehouse simulator for testing how robots share aisles while pickup and delivery jobs arrive. A learned policy and two classical controllers use the same dispatcher. One classical controller plans each robot's shortest path independently. The other reserves the next cell for each robot in rotating priority order.

## Try Dispatch Room

Replay the local policy and the reservation planner side by side. Scrub to a tick, select a robot, close an aisle cell or take robot 1 offline. The service generates both trajectories from the same jobs and starting positions. [Run the demo](docs/dispatch-room.md)

![Dispatch Room showing the two controllers during a robot outage](docs/dispatch-room.png)

[Download Dispatch Room for local use](https://github.com/Maisha2001/multi-agent-warehouse-routing/releases/tag/v1.0.0). The ZIP includes the web interface and model. Follow the [Python setup instructions](docs/demo-download.md).

## Final evaluation

On 64 held-out simulated workloads, the reservation planner delivered **1,376 of 1,536 jobs**. The three learned policies delivered 809–890 jobs on their own and 1,049–1,092 with centralized recovery. The planner finished 31 queues. The unassisted policies finished zero or one queue each. All 448 trajectories passed the simulator’s collision checks. [Results, limitations and reproduction instructions](docs/final-evaluation.md)

## Run the comparison

Use Python 3.13 in a virtual environment. From the repository root:

```sh
python -m pip install -r requirements-policy.txt
python -m unittest discover -s tests -v
python -m warehouse.evaluate --verify results/development.json
```

To save a new report, pass `--output report.json`. Each episode records a scenario fingerprint, a trajectory fingerprint, deliveries, makespan, blocked moves and stalls.

## Development results

Both controllers ran the same 40 scenarios across two layouts, two fleet/load settings and ten seeds. Each scenario offered 18 jobs and allowed up to 140 ticks. The dispatcher gave idle robots the oldest available jobs, using OR-Tools to minimize total distance to pickup.

| Controller | Jobs delivered / offered | All jobs delivered | Deliveries per 100 ticks | Rejected robot moves | Episodes with a stall |
| --- | ---: | ---: | ---: | ---: | ---: |
| Independent shortest paths | 136 / 720 | 0 / 40 | 2.43 | 13,537 | 39 / 40 |
| One-step reservations | 674 / 720 | 22 / 40 | 14.26 | 0 | 0 / 40 |

The reservation planner finished 22 workloads in an average of 100.3 ticks. Unfinished episodes have a null makespan. Throughput counts all deliveries and elapsed ticks, including unfinished episodes. A stall is at least eight consecutive ticks with outstanding work and no robot motion, pickup or delivery. This flags gridlock but can miss robots that keep moving without finishing jobs. The independent trajectory check found zero shared cells or head-on swaps under either controller. Both run behind the simulator's collision rules. [Episode results](results/development.json)

## Shared routing policy

Each robot runs the same small actor on its own 28 local observations. Flax supplies the actor and value heads. The actor samples one of five actions, masking moves into adjacent walls. During training, every robot receives the fleet's deliveries and pickup bonus plus progress toward its own assigned target. The simulator resolves all simultaneous moves.

On the 40 development scenarios, the saved actor delivered **187 of 720 jobs** (3.34 per 100 ticks), with 966 rejected robot moves. It finished none of the 40 queues before timeout. The reservation planner delivered 674 jobs and finished 22 queues with full map and fleet visibility. [Per-episode evidence](results/policy-v1/development.json)

```sh
python -m warehouse.policy_report results/policy-v1/policy.npz --verify results/policy-v1/development.json
python -m warehouse.train --seed 17 --updates 128 --output local-training
```

Training uses synchronous advantage actor-critic with 6 environments, 4 robots and 32-tick rollouts. The single hidden layer has 64 tanh units. Discount is 0.97, trace decay 0.9, and Adam learning rate 0.001. Each delivery earns 1 shared reward, each pickup 0.2, and a one-cell decrease in Manhattan distance to the robot's pre-step assigned target earns 0.12 (an increase costs 0.12). Resets stop the return at the 140-tick workload limit. Training seed 17 produced 98,304 robot decisions. Training scenario seeds start at 10,000. Evaluation reuses the frozen planner workloads and fixes the action sampling seed per scenario. The checkpoint contains inference weights for both heads. GitHub checks the saved model's replay. Retraining can vary across numerical backends. [Training curve](results/policy-v1/training.json)

## Training with increasing load

Across three training seeds, increasing the job arrival rate in stages and training at full load from the start both averaged **422 of 720 jobs delivered**. The reservation planner delivered 674. [Paired results, learning curves and replay instructions](docs/arrival-curriculum.md)

## Traffic recovery and training rewards

When an assigned robot went eight ticks without getting closer to its target, a central planner could take over for four ticks. With this fallback, the three saved actors averaged **528.3 of 720 jobs** on the development workloads. The actors alone averaged 422, and the reservation planner alone delivered 674. [Reward comparisons, recovery counts and unfinished jobs](docs/traffic-recovery.md)

## Transfer to unfamiliar layouts

On two new warehouse layouts, the reservation planner delivered **2,072 of 3,072 jobs**. Across three training seeds, the actors with centralized recovery delivered 1,383–1,527. The benchmark includes burst arrivals, shared-station traffic and a 20-tick robot outage. [Transfer results and latency](docs/transfer.md)

## Simulation rules

Each robot waits or moves one cell north, east, south or west per tick. Robots propose moves simultaneously. Walls, shared destinations and head-on swaps block movement. Blocking propagates to followers. Following a robot that vacates its cell and rotating around an open cycle are legal. On reaching its assigned pickup, a robot collects one job. Delivery happens on a later tick at the destination. Newly released jobs become visible for the next decision. Idle robots target their starting cells.

The Gymnasium environment accepts one action per robot and returns a shared reward equal to deliveries that tick. Each robot observes a 5 by 5 patch of walls and other robots, the offset to its current target, and its job phase. The classical planners have access to the full floor plan and current fleet positions.

The maps and workload generator are original simulation assets. The development settings use two robots with a mean arrival interval of five ticks, or four robots with a mean interval of three ticks. Workload seeds fix starting positions, release times and station pairs independently of the controller. These results measure simulated routing on those settings. Unseen layouts and physical warehouse performance are outside this comparison.
