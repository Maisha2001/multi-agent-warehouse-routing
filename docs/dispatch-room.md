# Dispatch Room

Use Python 3.13 in a virtual environment and Node.js 24 with npm. Run these commands from the repository root:

```sh
python -m pip install -r requirements.txt
npm ci --prefix web
npm --prefix web run build
python -m warehouse.service --port 8067
```

Open [Dispatch Room](http://127.0.0.1:8067) on the same computer. Stop the service with Ctrl+C. The demo uses the committed constant-load checkpoint for training seed 23. Inference runs on CPU using NumPy; the training environment is optional.

Choose a layout, traffic level, controller and seed, then select **Load scenario**. Both panels receive the same 18 jobs and robot starts. Click a robot to inspect its job and target in both panels. Play, step or scrub to any tick. A panel that finishes first holds its final frame.

For the pictured scenario, choose **Cross-dock**, **Busy**, **Policy + recovery** and seed **1092**. Enable the aisle closure and outage. At tick 55, robot 1 is immobilized in both panels. The policy with recovery has delivered two jobs and the planner five. The disabled robot keeps its assigned job until service returns at tick 68.

![Matched warehouse replays at tick 55](dispatch-room.png)

## Local API

`GET /api/replay` accepts the options below. It returns the grid, shared workload fingerprint, maximum tick and two frame sequences. Each frame includes positions, targets, job phases, queue counts and events. The server binds to loopback and caches up to eight scenarios.

| Option | Accepted values | Default |
| --- | --- | --- |
| layout | parallel, crossdock | parallel |
| load | quiet (2 robots), busy (4 robots) | busy |
| policy | actor, recovery | recovery |
| seed | 1000–1999 | 1081 |
| closure | true, false | false |
| outage | true, false | false |

The closure is a fixed obstacle present from tick zero. The outage blocks motion and service for robot 1 on ticks 48–67. These generated demo workloads use the development maps and a separate seed range. They illustrate controller behavior; benchmark scores are in the published experiments.

## Verification

`python -m warehouse.check_service` starts a temporary local server and exercises all 32 layout, load, policy, closure and outage combinations at seed 1081. It checks the shared workloads and all returned frames. The recorded run covered 64 trajectories and 8,278 frames. Full response times had a median of 50.68 ms and p95 of 66.75 ms on the test machine. Times include generation, serialization and reading the response over loopback. The timing excludes browser rendering. Separate desktop and mobile checks exercised the interface. [Service check](../results/replay-service.json)

After building, run the browser tests from the web directory with `npx playwright install chromium` and `npm test`. They start and stop their own loopback server. The tests cover play, pause, restart, keyboard scrubbing, robot inspection, scenario changes, outages and mobile layout. The full Python test suite uses `requirements-policy.txt`.

## Download or build the demo ZIP

The [v1.0.0 release](https://github.com/Maisha2001/multi-agent-warehouse-routing/releases/tag/v1.0.0) includes a built web interface, inference service, and its checkpoint. To assemble a fresh ZIP after building the frontend, run `python tools/package_demo.py dispatch-room.zip` from the repository root. [Run the downloaded demo](demo-download.md)
