"""Exercise policy workers with synthetic 640 x 480 inputs. Never connects a robot."""
from pathlib import Path
import argparse
import sys
import time
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'station'))
from so101_dp60k import JOINTS, connect_policy


def check(key):
    pi05 = key in ("pi05", "cotrain")
    opts = dict(local=not pi05 and key!="dp60", pi05=pi05, act=key=="act", trim=key=="dp",
                rtc=key!="act", output_steps=15, cotrain=key=="cotrain")
    rgb = np.zeros((480,640,3), np.uint8)
    frame = dict.fromkeys(JOINTS, 0.)
    pair = [dict(frame, top=rgb, wrist=rgb)] * 2
    with connect_policy(True, **opts) as (predict, info):
        chunk = predict(pair, 90)
        assert chunk.shape == (15,6) and np.isfinite(chunk).all()
        nxt = predict(pair, 60, chunk[-4:].tolist() if opts['rtc'] else ())
        assert nxt.shape == chunk.shape and np.isfinite(nxt).all()
        print(key, info.get("sampler"), info.get("gpu"), "RTC", info["rtc"], "OK", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("models", choices=["act","dp","legacy","pi05","cotrain","dp60"], nargs="+")
    for key in parser.parse_args().models:
        check(key)
