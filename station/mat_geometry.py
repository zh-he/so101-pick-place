"""SO-101 display-only desk mat measurements in calibrated top-camera pixels."""
from dataclasses import dataclass
import json
from pathlib import Path

import cv2
import numpy as np

DATA = json.loads(Path(__file__).with_name("mat_targets.json").read_text(encoding="utf-8"))
K = np.asarray(DATA["K"], dtype=float)
D = np.asarray(DATA["D"], dtype=float)
WIDTH, HEIGHT = DATA["image_size"]
L, W = DATA["mat_mm"]
RECT = np.float32([[-L/2,-W/2],[L/2,-W/2],[L/2,W/2],[-L/2,W/2]])


def transform(matrix, points):
    return cv2.perspectiveTransform(np.float64(points).reshape(-1,1,2), matrix).reshape(-1,2)


def raw_pixels(points):
    normalized = transform(np.linalg.inv(K), points)
    return cv2.projectPoints(np.c_[normalized, np.ones(len(points))], np.zeros(3),
                             np.zeros(3), K, D)[0][:,0,:]


def center(corners):
    return transform(cv2.getPerspectiveTransform(RECT, np.float32(corners)), [[0,0]])[0]


def perimeter(corners):
    # Straight edges in the plane curve slightly on the raw camera image.
    line = np.concatenate([np.linspace(a,b,20,endpoint=False)
                           for a,b in zip(corners,np.roll(corners,-1,axis=0))])
    return raw_pixels(np.vstack([line,line[0]]))


@dataclass
class Target:
    name: str
    points: np.ndarray
    middle: np.ndarray
    plane: np.ndarray

    @classmethod
    def from_dict(cls, entry):
        corners = np.float64(entry["corners"])
        origin = "仿真" if entry["source"]=="sim" else "真机"
        group = "主位置" if entry["group"]=="main" else "次位置"
        name = f'{origin} · {group}  {entry["count"]}/{entry["total"]}'
        return cls(name, perimeter(corners), raw_pixels([center(corners)])[0],
                   cv2.getPerspectiveTransform(np.float32(corners), RECT))

    def offset(self, observation):
        # Positive display x goes right, y goes down. The horizontal edge of
        # the target defines the in-plane zero for the small rotation reading.
        local = transform(self.plane, observation)
        v = local[1]-local[0]+local[2]-local[3]
        dx, dy = -center(local)
        return float(dx), float(dy), float(-np.degrees(np.arctan2(v[1],v[0])))


TARGETS = [Target.from_dict(row) for row in DATA["references"]]


def _edge(points, horizontal):
    """Robustly fit a line, ignoring missing segments under the arm and cup."""
    if len(points)<42:
        return None
    # Use a coarse consensus over possible mat slopes before refining. An arm
    # cutting into a side must not pull the fitted edge toward the mat centre.
    x,y = points.T if horizontal else points[:,::-1].T
    span = np.ptp(x)
    if span < (145 if horizontal else 70):
        return None
    slope = 0.
    best = 0
    for m in np.linspace(-.27,.27,19):
        residual = y - m*x
        hist = np.bincount(np.clip(((residual+250)/4).astype(np.int32),0,299),minlength=300)
        pairs = hist[1:]+hist[:-1]
        peak = int(pairs.argmax())
        if pairs[peak] > best:
            best = int(pairs[peak])
            slope, intercept = m, (peak+1)*4-250
    for tol in (7.,3.,2.4):
        keep = abs(y - slope*x - intercept) < tol
        if keep.sum() < (90 if horizontal else 42) or np.ptp(x[keep]) < .29*span:
            return None
        xx, yy = x[keep], y[keep]
        delta = xx-xx.mean()
        slope = (delta @ yy)/(delta @ delta)
        intercept = yy.mean()-slope*xx.mean()
    if abs(slope) > .28:
        return None
    return [-slope,1.,-intercept] if horizontal else [1.,-slope,-intercept]


def measure(rgb):
    """Fit the blue mat on a 640x480 RGB image. Never draw on the input array."""
    if getattr(rgb,"shape",None) != (HEIGHT,WIDTH,3) or rgb.dtype != np.uint8:
        return None
    region = rgb[132:,:]
    r, g, b = cv2.split(region)
    mask = cv2.inRange(region, (0,0,53), (115,255,255))
    mask[cv2.subtract(b,r) <= 26] = 0
    mask[cv2.subtract(b,g) < 6] = 0
    mask = cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))
    contours = cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE,
                                offset=(0,132))[0]
    if not contours:
        return None
    biggest = max(contours,key=cv2.contourArea)
    if not 30000 < cv2.contourArea(biggest) < 90000:
        return None
    x,y = biggest[:,0,:].T
    lines = []
    for horizontal, first in [(True,True),(False,False),(True,False),(False,True)]:
        a,b = (x,y) if horizontal else (y,x)
        low, high = int(a.min()), int(a.max())
        spread = high-low
        sides = np.full(spread+1,999 if first else -1,np.int32)
        (np.minimum if first else np.maximum).at(sides,a-low,b)
        axis = np.arange(low,high+1)
        keep = (axis>low+.10*spread)&(axis<high-.10*spread)
        q = np.column_stack((axis[keep],sides[keep]))
        if not horizontal:
            q = q[:,::-1]
        q = cv2.undistortPoints(np.float64(q).reshape(-1,1,2),K,D,P=K)[:,0,:]
        edge = _edge(q,horizontal)
        if edge is None:
            return None
        lines.append(edge)
    v = np.cross(np.roll(lines,1,axis=0),lines)
    if np.min(abs(v[:,2])) < .7:
        return None
    quad = v[:,:2]/v[:,2:]
    lengths = np.linalg.norm(quad-np.roll(quad,-1,axis=0),axis=1)
    if (np.any(lengths<[305,182,268,182]) or np.any(lengths>[370,242,334,242])
            or abs(lengths[1]-lengths[3])>20 or np.any(quad < [4,133])
            or np.any(quad > [635,477]) or not cv2.isContourConvex(np.float32(quad))):
        return None
    return quad
