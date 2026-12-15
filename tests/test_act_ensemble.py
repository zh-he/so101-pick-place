"""Offline ACT merge and rollout checks. No hardware or policy process."""
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "station"))
from act_ensemble import ActEnsemble, ensemble_window
from so101_dp_rollout import run_dp_take, JOINTS


class EnsembleTest(unittest.TestCase):
    def test_alignment_and_partial_overlap(self):
        model = ActEnsemble(3)
        first = np.arange(30.).reshape(5,6)
        second = first + 100
        np.testing.assert_equal(model.accept(0,first),first[:3])
        result = model.accept(3,second)
        np.testing.assert_allclose(result[:2],(first[3:]+np.exp(-.01)*second[:2])/(1+np.exp(-.01)))
        np.testing.assert_allclose(result[2],second[2])
        self.assertEqual(model.merged_steps,2)
        np.testing.assert_equal(model.accept(10,first),first[:3])
        model.clear()
        np.testing.assert_equal(model.accept(13,second),second[:3])

    def test_constant_stream_bounded_and_checked(self):
        model = ActEnsemble(10)
        for i in range(0,300,10):
            z = np.repeat(np.arange(i,i+100)[:,None],6,axis=1)
            np.testing.assert_allclose(model.accept(i,z),z[:10])
        self.assertEqual(len(model.history),10)
        with self.assertRaises(ValueError):
            ensemble_window(32,32)
        with self.assertRaises(ValueError):
            model.accept(300,np.full((100,6),np.nan))

    def test_rollout_with_holds_and_rejection(self):
        for rejected in (False, True):
            session = SimpleNamespace(fps=30, act_ensemble=True, chunk_steps=2, rtc_enabled=False,
                                      shutdown=Mock(), events={"exit_early":False})
            session.shutdown.is_set.return_value = False
            robot = Mock(is_connected=False)
            robot.send_action.side_effect = lambda goal: goal
            observations = [dict.fromkeys(JOINTS,0.) for _ in range(9)]
            if rejected:
                for row in observations[5:]:
                    row[JOINTS[0]] = 5.
            robot.get_observation.side_effect = observations
            cfg = SimpleNamespace(dataset=SimpleNamespace(episode_time_s=10,single_task="offline"))
            dataset = Mock()
            samples = []
            def sample(frame):
                samples.append(frame["action"])
                if len(samples) == 7 + int(rejected):
                    session.events["exit_early"] = True
            session.sample = sample
            pool = Mock()
            def resolved(values):
                result = Future()
                result.set_result(np.repeat(np.array(values)[:,None],6,axis=1))
                return result
            pool.submit.side_effect = [resolved([1,2,3,4]),resolved([5,6,7,8]),resolved([8,9,10,11])]
            helper = SimpleNamespace(build_dataset_frame=lambda _, obs, name: {name:obs[JOINTS[0]]})
            with patch.dict(sys.modules,{"lerobot.utils.feature_utils":helper}):
                run_dp_take(session,cfg,robot,dataset,pool,Mock(),True)
            self.assertEqual(session.trial_metrics["rejected_chunks"],int(rejected))
            self.assertEqual(samples[:5],[0.,0.,1.,2.,2.])
            if rejected:
                self.assertEqual(samples[-2:],[8.,9.])
            else:
                self.assertAlmostEqual(samples[-2],(3+5*np.exp(-.01))/(1+np.exp(-.01)))
                self.assertAlmostEqual(samples[-1],(4+6*np.exp(-.01))/(1+np.exp(-.01)))
