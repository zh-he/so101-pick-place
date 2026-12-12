"""An arm that is not folded (unlike every demonstration start) never starts the policy."""
from pathlib import Path
import sys, tempfile
from types import SimpleNamespace
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "station"))
import so101_review_gui as gui
from so101_policy_sr import run_scored_trials
from so101_trial_reset import JOINTS

extended = dict(zip(JOINTS, [-42.5, 18.5, 8.8, -5.5, -15.9, 47.9]))  # a measured policy ending
s = gui.ReviewSession()
s.listener = lambda: (None, s.events)
presses = []
def wait(timeout):
    presses.append(s.notice)
    if len(presses) >= 3:
        s.shutdown.set()
    return True
s.next_trial = SimpleNamespace(clear=lambda: None, wait=wait)
robot = SimpleNamespace(get_observation=lambda: dict(extended))
with tempfile.TemporaryDirectory() as tmp:
    run_scored_trials(s, SimpleNamespace(root=tmp, num_episodes=1),
                      SimpleNamespace(has_pending_frames=lambda: False), robot, {},
                      lambda: sys.exit("policy started from an extended pose"))
assert "没有收起" in presses[-1] and s.attempt == 0
print("PASS an arm that is not folded blocks all policy actions and tells the operator why")
