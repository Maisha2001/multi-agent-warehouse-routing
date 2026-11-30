"""Exercise all 32 demo configurations through an actual loopback HTTP server."""
import json
from http.server import ThreadingHTTPServer
from itertools import product
from threading import Thread
import time
from urllib.parse import urlencode
from urllib.request import urlopen

import numpy as np

from .replay import replay
from .service import Handler


class QuietHandler(Handler):
    def log_message(self, format, *args):
        pass


def check():
    replay.cache_clear()
    elapsed=[]
    frames=payload_bytes=0
    with ThreadingHTTPServer(("127.0.0.1",0),QuietHandler) as server:
        thread=Thread(target=server.serve_forever,daemon=True)
        thread.start()
        try:
            for layout,load,policy,outage,closure in product(("parallel","crossdock"),("quiet","busy"),
                                                            ("actor","recovery"),("true","false"),("true","false")):
                query=urlencode(dict(layout=layout,load=load,policy=policy,outage=outage,closure=closure,seed=1081))
                start=time.perf_counter()
                with urlopen(f"http://127.0.0.1:{server.server_port}/api/replay?{query}", timeout=10) as res:
                    body=res.read()
                elapsed.append(1000*(time.perf_counter()-start))
                data=json.loads(body)
                payload_bytes+=len(body)
                first,second=data["lanes"]
                if first["workload"]!=second["workload"]:
                    raise RuntimeError("mismatched job streams")
                for lane in data["lanes"]:
                    previous=0
                    for tick,frame in enumerate(lane["frames"]):
                        cells={tuple(c) for c in frame["positions"]}
                        if frame["tick"]!=tick or len(cells)!=data["robots"]:
                            raise RuntimeError("invalid frame")
                        if not previous<=frame["delivered"]<=frame["released"]<=data["jobs"]:
                            raise RuntimeError("invalid job counts")
                        if any(data["rows"][r][c]=="#" for r,c in cells):
                            raise RuntimeError("robot outside floor")
                        previous=frame["delivered"]
                        frames+=1
        finally:
            server.shutdown()
            thread.join()
    return dict(configurations=len(elapsed),lanes=len(elapsed)*2,frames=frames,total_response_bytes=payload_bytes,
                median_ms=round(float(np.median(elapsed)),2),p95_ms=round(float(np.percentile(elapsed,95)),2),
                scope="Sequential uncached replay requests on loopback; response body read included, client parsing and rendering excluded.")


if __name__=="__main__":
    print(json.dumps(check(),indent=2))
