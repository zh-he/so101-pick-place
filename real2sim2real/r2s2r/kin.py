"""SO-101 kinematics: forward kinematics, a 5-DOF IK, and the jaw-opening model.

Tool frame = the `gripperframe` site of the MJCF, between the jaw tips:
  x = approach direction (out of the gripper),
  z = jaw opening direction (fixed jaw at -z, moving jaw swings towards +z),
  y = z cross x.
"""

from __future__ import annotations

import functools

import mujoco
import numpy as np

from .scene import JOINTS, SO101_XML

# Depth of the grasp point behind the jaw tips, along the approach axis (m).
GRASP_DEPTH = 0.012


class Kin:
    def __init__(self):
        self.model = mujoco.MjModel.from_xml_path(str(SO101_XML))
        self.data = mujoco.MjData(self.model)
        m = self.model
        self.site = m.site("gripperframe").id
        self.qadr = np.array([m.joint(n).qposadr[0] for n in JOINTS])
        self.dadr = np.array([m.joint(n).dofadr[0] for n in JOINTS])
        self.lo = np.array([m.joint(n).range[0] for n in JOINTS])
        self.hi = np.array([m.joint(n).range[1] for n in JOINTS])
        self._jp = np.zeros((3, m.nv))
        self._jr = np.zeros((3, m.nv))
        self._build_gripper_table()

    # ---------------------------------------------------------------- FK
    def fk(self, q) -> tuple[np.ndarray, np.ndarray]:
        """q: at least the 5 arm joints (rad). Returns tool position and 3x3 rotation."""
        d = self.data
        d.qpos[self.qadr[: len(q)]] = q
        mujoco.mj_kinematics(self.model, d)
        return d.site_xpos[self.site].copy(), d.site_xmat[self.site].reshape(3, 3).copy()

    # ---------------------------------------------------------------- gripper
    def _in_tool(self, p):
        d = self.data
        return d.site_xmat[self.site].reshape(3, 3).T @ (p - d.site_xpos[self.site])

    def _build_gripper_table(self):
        m, d = self.model, self.data
        d.qpos[:] = 0
        gs = np.linspace(self.lo[5], self.hi[5], 80)
        fixed = m.geom("fixed_jaw_box5").id
        moving = [m.geom(n).id for n in ("moving_jaw_box2", "moving_jaw_box3")]
        openings = []
        for g in gs:
            d.qpos[self.qadr[5]] = g
            mujoco.mj_kinematics(m, d)
            zf = self._in_tool(d.geom_xpos[fixed])[2] + 0.001
            zm = min(self._in_tool(d.geom_xpos[i])[2] for i in moving) - 0.001
            openings.append(zm - zf)
        self._g = gs
        self._open = np.maximum.accumulate(np.array(openings))
        d.qpos[self.qadr[5]] = 0
        mujoco.mj_kinematics(m, d)
        self.fixed_jaw_z = float(self._in_tool(d.geom_xpos[fixed])[2] + 0.001)  # inner face, tool frame
        self.tip_x = float(self._in_tool(d.geom_xpos[m.geom("fixed_jaw_sph_tip1").id])[0])
        # Beyond ~1.1 rad the moving jaw has swung so far back that its tip no longer reaches the object.
        self.max_grip = 1.1
        self.max_opening = float(self.opening(self.max_grip))

    def opening(self, g: float) -> float:
        """Gap between the jaw pads (m) at gripper joint angle g (rad)."""
        return float(np.interp(g, self._g, self._open))

    def grip_for_opening(self, width: float) -> float:
        """Gripper joint angle (rad) whose pad gap equals `width` (clipped to the joint range)."""
        return float(np.clip(np.interp(width, self._open, self._g), self.lo[5], self.hi[5]))

    # ---------------------------------------------------------------- IK
    def ik(
        self,
        pos,
        approach,
        closing=None,
        q0=None,
        iters: int = 150,
        rot_weight: float = 0.05,
        lock_roll: bool = False,
    ) -> tuple[np.ndarray, float, float]:
        """Solve the 5 arm joints for a tool position, approach axis and (optionally) jaw axis.

        approach: unit vector the tool x axis should point along.
        closing:  unit vector the tool z axis should align with (projected normal to approach); None = free.
        lock_roll: keep the wrist-roll joint at its q0 value (use with closing=None).
        Returns (q5, position error in m, orientation error in rad).
        """
        m, d = self.model, self.data
        pos = np.asarray(pos, float)
        a_t = np.asarray(approach, float) / np.linalg.norm(approach)
        c_t = None
        if closing is not None:
            c_t = np.asarray(closing, float) - np.dot(closing, a_t) * a_t
            c_t /= np.linalg.norm(c_t)
        q = np.array(q0[:5] if q0 is not None else self.seed(pos), float)
        n = 4 if lock_roll else 5
        dof = self.dadr[:n]
        for _ in range(iters):
            d.qpos[self.qadr[:5]] = q
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            R = d.site_xmat[self.site].reshape(3, 3)
            a, c = R[:, 0], R[:, 2]
            e_rot = np.cross(a, a_t)
            if c_t is not None:
                e_rot = e_rot + a_t * np.dot(np.cross(c, c_t), a_t)
            e_pos = pos - d.site_xpos[self.site]
            mujoco.mj_jacSite(m, d, self._jp, self._jr, self.site)
            Jr = self._jr[:, dof]
            if c_t is None:  # leave rotation about the approach axis free
                P = np.eye(3) - np.outer(a_t, a_t)
                Jr, e_rot = P @ Jr, P @ e_rot
            J = np.vstack([self._jp[:, dof], rot_weight * Jr])
            e = np.r_[e_pos, rot_weight * e_rot]
            if np.linalg.norm(e) < 1e-6:
                break
            dq = np.linalg.solve(J.T @ J + 1e-5 * np.eye(n), J.T @ e)
            q[:n] = np.clip(q[:n] + np.clip(dq, -0.15, 0.15), self.lo[:n], self.hi[:n])
        p, R = self.fk(q)
        ang = float(np.arccos(np.clip(np.dot(R[:, 0], a_t), -1, 1)))
        if c_t is not None:
            c_proj = R[:, 2] - np.dot(R[:, 2], a_t) * a_t
            ang = max(ang, float(np.arccos(np.clip(np.dot(c_proj / (np.linalg.norm(c_proj) + 1e-9), c_t), -1, 1))))
        return q, float(np.linalg.norm(p - pos)), ang

    def seed(self, pos) -> np.ndarray:
        """A reasonable elbow-up starting guess facing the target."""
        return np.array([np.arctan2(pos[1], pos[0]), 0.0, 0.4, 1.0, 0.0])

    def ik_best(self, pos, approach, closing=None, q0=None, pos_tol=0.002, ang_tol=np.deg2rad(4)):
        """Try the warm start first, then generic seeds. Returns (q5, ok, pos_err, ang_err)."""
        seeds = ([np.asarray(q0[:5], float)] if q0 is not None else []) + [
            self.seed(pos),
            np.array([np.arctan2(pos[1], pos[0]), -0.6, 1.0, 1.0, 0.0]),
            np.array([np.arctan2(pos[1], pos[0]), 0.5, -0.3, 1.2, 0.0]),
        ]
        best = None
        for s in seeds:
            q, pe, ae = self.ik(pos, approach, closing, s)
            cand = (q, pe < pos_tol and ae < ang_tol, pe, ae)
            if cand[1]:
                return cand
            if best is None or pe + 0.05 * ae < best[2] + 0.05 * best[3]:
                best = cand
        return best


@functools.lru_cache(maxsize=1)
def kin() -> Kin:
    return Kin()


def tool_rotation(approach, closing) -> np.ndarray:
    """Rotation matrix [x=approach, y, z=closing] with closing made orthogonal to approach."""
    a = np.asarray(approach, float) / np.linalg.norm(approach)
    c = np.asarray(closing, float) - np.dot(closing, a) * a
    c /= np.linalg.norm(c)
    return np.c_[a, np.cross(c, a), c]
