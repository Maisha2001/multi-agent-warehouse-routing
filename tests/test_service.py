import json
from threading import Thread
import unittest
from urllib.error import HTTPError
from urllib.request import urlopen
from http.server import ThreadingHTTPServer

from warehouse.evaluate import episode
from warehouse.replay import Scenario, replay
from warehouse.service import Handler, scenario


class ReplayTests(unittest.TestCase):
    def test_default_planner_matches_independent_runner(self):
        data=replay(Scenario())
        reference=episode("parallel",4,3,1081,"reserved")
        policy,planner=data["lanes"]
        self.assertEqual(policy["workload"],planner["workload"])
        self.assertEqual(planner["workload"],reference["scenario_sha256"])
        end=planner["frames"][-1]
        self.assertEqual((end["delivered"],end["tick"],end["rejected"]),
                         (reference["delivered"],reference["ticks"],reference["rejected_robot_moves"]))

    def test_closure_and_outage_have_visible_effect(self):
        spec=Scenario(layout="crossdock",closure=True,outage=True,seed=1092)
        data=replay(spec)
        r,c=data["closure"]
        self.assertEqual(data["rows"][r][c],"#")
        for lane in data["lanes"]:
            frames=lane["frames"]
            self.assertTrue(all(f["phases"][0]=="Offline" for f in frames[48:68]))
            self.assertEqual(frames[48]["positions"][0],frames[68]["positions"][0])
            self.assertNotEqual(frames[68]["phases"][0],"Offline")
            self.assertTrue(all((r,c) not in f["positions"] for f in frames))

    def test_input_validation(self):
        for query in ("layout=missing","unknown=yes","seed=42","seed=1001&seed=1002","closure=yes"):
            with self.assertRaises(ValueError):
                scenario(query)


class ServiceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server=ThreadingHTTPServer(("127.0.0.1",0), Handler)
        cls.thread=Thread(target=cls.server.serve_forever,daemon=True)
        cls.thread.start()
        cls.url=f"http://127.0.0.1:{cls.server.server_port}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join()

    def test_http_response_is_deterministic(self):
        with urlopen(self.url+"/api/replay?seed=1093&policy=actor",timeout=10) as res:
            self.assertEqual(res.headers.get_content_type(),"application/json")
            first=res.read()
        with urlopen(self.url+"/api/replay?seed=1093&policy=actor",timeout=10) as res:
            self.assertEqual(first,res.read())
        data=json.loads(first)
        self.assertEqual(data["lanes"][0]["name"],"Local policy")

    def test_invalid_request_is_reported(self):
        with self.assertRaises(HTTPError) as err:
            urlopen(self.url+"/api/replay?seed=2000",timeout=10)
        self.assertEqual(err.exception.code,400)
        err.exception.close()
