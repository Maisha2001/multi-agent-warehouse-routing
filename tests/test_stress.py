import unittest

from warehouse.dispatch import Job
from warehouse.stress import StressWarehouse, TRANSFER_MAPS
from warehouse.layout import DEVELOPMENT_LAYOUTS
from warehouse.transfer import groups


class StressTests(unittest.TestCase):
    def make(self, outage=True, generator="waves"):
        env = StressWarehouse("islands",generator,"light",outage)
        env.reset(seed=92)
        return env

    def test_maps_are_disjoint_and_connected(self):
        self.assertTrue(set(TRANSFER_MAPS).isdisjoint(DEVELOPMENT_LAYOUTS))
        for name in TRANSFER_MAPS:
            env=StressWarehouse(name,"hub","crowded",True)
            self.assertEqual(len(env.layout.distances(env.layout.stations[0])),len(env.layout.floor))

    def test_fault_is_paired_with_same_jobs_and_starts(self):
        yes,no = self.make(),self.make(False)
        self.assertEqual((yes._schedule,yes.positions),(no._schedule,no.positions))
        for tick, expected in ((47,()),(48,(0,)),(67,(0,)),(68,())):
            yes.tick=tick
            self.assertEqual(yes.disabled_robots(),expected)

    def test_distinct_arrival_generators(self):
        waves=self.make()._schedule
        self.assertEqual([j.release for j in waves[:4]],[0]*4)
        self.assertGreater(waves[4].release,0)
        env=self.make(generator="hub")
        self.assertTrue(all(env.layout.stations[0] in (j.pickup,j.dropoff) for j in env._schedule))
        self.assertTrue(all(j.pickup!=j.dropoff for j in env._schedule))

    def test_disabled_robot_keeps_load_until_repair(self):
        env=self.make()
        job=Job(100,0,(1,1),(1,2))
        env.positions=[(1,2),(1,3)]
        env.assignments=[job,None]
        env.loaded=[True,False]
        env.tick=67
        _,_,_,_,info=env.step([4,0])
        self.assertEqual((env.positions[0],env.assignments[0],info["delivered"]),((1,2),job,[]))
        _,_,_,_,info=env.step([0,0])
        self.assertEqual(info["delivered"],[100])

    def test_disabled_idle_robot_receives_no_new_job(self):
        env=self.make()
        env.tick=50
        env.assignments=[None,None]
        env.pending=[Job(100,0,(1,1),(1,2)),Job(101,0,(1,2),(1,1))]
        env._release_and_dispatch()
        self.assertIsNone(env.assignments[0])
        self.assertIsNotNone(env.assignments[1])

    def test_throughput_includes_censored_runs(self):
        a=dict(controller="actor",layout="test",generator="hub",load="light",outage=False,
               ticks=10,offered=2,delivered=2,makespan=10,longest_stall=0,rejected_moves=0)
        b=dict(a,ticks=20,delivered=1,makespan=None)
        cell=groups([a,b])[0]
        self.assertEqual((cell["completed"],cell["mean_completed_makespan"],cell["deliveries_per_100_ticks"]),
                         (1,10,10))
