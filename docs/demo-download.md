# Run Dispatch Room

Extract the entire ZIP into a folder. Install Python 3.13 and run these commands from that folder.

On Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m warehouse.service --port 8067
```

On macOS or Linux:

```sh
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m warehouse.service --port 8067
```

Open [Dispatch Room on your computer](http://127.0.0.1:8067). Choose a layout, traffic level and policy, then select **Load scenario**. Both controllers start with the same jobs. Select **Play** or scrub the timeline to see how their decisions differ. Click a robot to inspect its assigned job. Toggle the aisle closure or robot outage and reload to try a disruption. Stop the server with Ctrl+C.

The ZIP includes the built web app and the seed-23 inference weights. The service runs on your CPU. For the benchmark, source code and build instructions, see [Multi-Agent Warehouse Routing](https://github.com/Maisha2001/multi-agent-warehouse-routing).
