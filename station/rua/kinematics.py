"""SO-101 base-frame EEF interface. No object features, trained actions, or example poses."""

import numpy as np
import so101_calibrate as cal

NAMES = cal.JOINTS + ["gripper"]
RATE = np.array([14.0, 17.0, 17.0, 18.0, 15.0, 18.0])
HZ = 30


class Interlock(RuntimeError):
    pass


def require(v, why):
    if not v:
        raise Interlock(why)


def fk(q):
    return cal.forward_kinematics(q[:5], "gripper_frame_link")


def eef(q):
    return np.r_[fk(q)[:3, 3] * 1000, np.sum(q[1:4]), q[4], q[5]]


def solve(seed, target):
    target = np.asarray(target, float)
    require(target.shape == (6,) and np.isfinite(target).all(), "expected x y z pitch roll opening")
    q = np.array(seed, float).copy()
    q[-2:] = target[-2:]

    def features(u):
        return np.r_[fk(u)[:3, 3] * 1000, 1.6 * sum(u[1:4])]

    for _ in range(110):
        v = features(q)
        err = target[:4] * [1, 1, 1, 1.6] - v
        if np.linalg.norm(err) < 0.02:
            return q
        j = np.stack([(features(q + 0.03 * k) - v) / 0.03 for k in np.eye(6)[:4]], axis=1)
        step = np.linalg.solve(j.T @ j + np.eye(4) * 0.015, j.T @ err)
        q[:4] += step / max(1.0, np.max(abs(step)) / 3)
    raise Interlock("local IK did not converge")


def plan(q0, targets, limits, rate):
    require(1 <= len(targets) <= 5 and 1 <= rate <= 18, "invalid path length or rate")
    q = np.asarray(q0, float)
    path = [q]
    for dest in targets:
        u = solve(q, dest)
        require(np.all(u >= limits[0]) and np.all(u <= limits[1]), "outside joint bounds " + str(u.round(2)))
        require(np.max(abs(u[:5] - q[:5])) <= 55, "joint change too large")
        d = u - q
        p0 = eef(q)
        dist = np.linalg.norm(p0[:3] - dest[:3])
        require(dist < 180, "split long EEF step")
        n = int(np.ceil(HZ * max(0.52, 1.90 * np.max(abs(d) / np.minimum(rate, RATE)), 1.9 * dist / 80)))
        t = np.arange(1, n + 1)[:, None] / n
        seg = q + d * t**3 * (10 - 15 * t + 6 * t * t)
        zmin = min(p0[2], dest[2])
        xyz = np.stack([fk(a)[:3, 3] * 1000 for a in seg])
        require(xyz[:, 2].min() >= max(-26.0, zmin - 4.0), "unexpected vertical dip")
        require(xyz[:, 0].min() > 85 and xyz[:, 2].max() < 280, "workspace exceeded")
        require(
            np.max(np.linalg.norm(np.diff(xyz, axis=0), axis=1), initial=0) * HZ < 110, "split fast EEF sweep"
        )
        path.extend(seg)
        q = u
    path = np.array(path)
    require(np.all(abs(np.diff(path, axis=0)) * HZ <= RATE + 0.01), "rate violation")
    return path
