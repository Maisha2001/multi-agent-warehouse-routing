# Multi-Agent Warehouse Routing

A small warehouse simulator for testing how robots share aisles while pickup and delivery jobs arrive. Two classical controllers use the same dispatcher. One plans each robot's shortest path independently. The other reserves the next cell for each robot in rotating priority order.

## Run the comparison

Use Python 3.13 in a virtual environment. From the repository root:

```sh
python -m pip install -r requirements.txt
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

## Simulation rules

Each robot waits or moves one cell north, east, south or west per tick. Robots propose moves simultaneously. Walls, shared destinations and head-on swaps block movement. Blocking propagates to followers. Following a robot that vacates its cell and rotating around an open cycle are legal. On reaching its assigned pickup, a robot collects one job. Delivery happens on a later tick at the destination. Newly released jobs become visible for the next decision. Idle robots target their starting cells.

The Gymnasium environment accepts one action per robot and returns a shared reward equal to deliveries that tick. Each robot observes a 5 by 5 patch of walls and other robots, the offset to its current target, and its job phase. The classical planners have access to the full floor plan and current fleet positions.

The maps and workload generator are original simulation assets. The development settings use two robots with a mean arrival interval of five ticks, or four robots with a mean interval of three ticks. Workload seeds fix starting positions, release times and station pairs independently of the controller. These results measure simulated routing on those settings. Learned policies, unseen layouts and physical warehouse performance are outside this comparison.
