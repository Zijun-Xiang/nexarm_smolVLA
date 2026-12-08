"""Scene calibration: from top-camera pixels to where the gripper has to go.

The calibration is taught, not measured: a cube is put somewhere on the mat, the top camera
finds it, and the person grasps it with the leader arm the way they did for the demonstrations.
The follower's joints at that moment, run through the forward kinematics, say where the grasp
point was. A handful of such pairs gives

* a homography from the cube's pixel position to its (x, y) on the table in the arm's frame,
* the grasp height over the mat as a plane z(x, y) (this absorbs small errors of the kinematic
  model and a mat that is not quite level),
* how the wrist roll relates to the cube's orientation.

Everything is stored in configs/scene_calibration.json.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .kinematics import ArmGeometry, forward

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PATH = ROOT / "configs" / "scene_calibration.json"


def background_path(calibration_path: Path = DEFAULT_PATH) -> Path:
    """The picture of the empty scene (arm parked, no cubes) saved next to a calibration."""
    return Path(calibration_path).with_name(Path(calibration_path).stem + "_background.png")


@dataclass
class Sample:
    u: float  # cube blob centre in the top image
    v: float
    box: list[list[float]]  # cube rectangle corners in the image
    joints: list[float]  # follower joints (driver units) while grasping it


@dataclass
class SceneCalibration:
    homography: list[list[float]] | None = None  # pixel -> (x, y) metres
    z_plane: list[float] = field(default_factory=lambda: [0.013, 0.0, 0.0])  # z = a + b*x + c*y
    roll_zero: float = -80.0  # wrist roll (driver units) for a cube square to the arm
    roll_sign: float = 1.0
    roll_fitted: bool = False  # False: the cube's orientation is ignored, roll_zero is used
    cube_size: float = 0.025  # metres
    workspace: list[list[int]] | None = None  # pixel polygon for the cube detector
    geometry: dict = field(default_factory=lambda: ArmGeometry().to_dict())
    samples: list[dict] = field(default_factory=list)
    report: dict = field(default_factory=dict)
    created: str = ""

    # ---------------------------------------------------------------- use
    @property
    def geo(self) -> ArmGeometry:
        return ArmGeometry.from_dict(self.geometry)

    def pixel_to_xy(self, u: float, v: float) -> tuple[float, float]:
        if self.homography is None:
            raise RuntimeError("No scene calibration yet: run scripts\\calibrate_scene.py first.")
        p = np.array(self.homography) @ np.array([u, v, 1.0])
        return float(p[0] / p[2]), float(p[1] / p[2])

    def xy_to_pixel(self, x: float, y: float) -> tuple[float, float]:
        p = np.linalg.inv(np.array(self.homography)) @ np.array([x, y, 1.0])
        return float(p[0] / p[2]), float(p[1] / p[2])

    def grasp_z(self, x: float, y: float) -> float:
        a, b, c = self.z_plane
        return a + b * x + c * y

    def yaw_of_box(self, box: list[list[float]]) -> float:
        """Direction of a cube edge in the arm's frame (degrees, modulo 90)."""
        pts = [self.pixel_to_xy(u, v) for u, v in box]
        angles = []
        for i in range(4):
            (x0, y0), (x1, y1) = pts[i], pts[(i + 1) % 4]
            angles.append(math.degrees(math.atan2(y1 - y0, x1 - x0)) % 90.0)
        return _circ_mean(angles, 90.0)

    # ---------------------------------------------------------------- fit
    def fit(self, samples: list[Sample]) -> dict:
        if len(samples) < 4:
            raise ValueError("At least 4 taught points are needed")
        if len(samples) >= 6:
            self._fit_pan_scale(samples)
        geo = self.geo
        poses = [forward(s.joints, geo) for s in samples]
        px = np.array([[s.u, s.v] for s in samples], np.float64)
        xy = np.array([[p.x, p.y] for p in poses], np.float64)
        z = np.array([p.z for p in poses])
        H, _ = cv2.findHomography(px, xy, 0)
        self.homography = H.tolist()
        pred = cv2.perspectiveTransform(px[None], H)[0]
        err_mm = np.linalg.norm(pred - xy, axis=1) * 1000
        # Leave-one-out error says more about new positions than the fit's own residual.
        loo = []
        if len(samples) >= 5:
            for i in range(len(samples)):
                keep = [j for j in range(len(samples)) if j != i]
                Hi, _ = cv2.findHomography(px[keep], xy[keep], 0)
                loo.append(float(np.linalg.norm(cv2.perspectiveTransform(px[None, i : i + 1], Hi)[0, 0] - xy[i]) * 1000))
        if len(samples) >= 6:
            A = np.c_[np.ones(len(z)), xy]
            self.z_plane = np.linalg.lstsq(A, z, rcond=None)[0].tolist()
        else:
            self.z_plane = [float(np.median(z)), 0.0, 0.0]
        z_err_mm = (z - np.array([self.grasp_z(*p) for p in xy])) * 1000
        self._fit_roll(samples, poses)
        self.samples = [asdict(s) for s in samples]
        self.report = {
            "points": len(samples),
            "pan_scale": round(geo.pan_scale, 3),
            "xy_residual_mm_max": round(float(err_mm.max()), 1),
            "xy_leave_one_out_mm": [round(e, 1) for e in loo],
            "grasp_z_mm": [round(float(v) * 1000, 1) for v in z],
            "z_residual_mm_max": round(float(np.abs(z_err_mm).max()), 1),
            "pitch_deg": [round(p.pitch, 1) for p in poses],
            "roll_fitted": self.roll_fitted,
            "roll_zero": round(self.roll_zero, 1),
            "roll_sign": self.roll_sign,
            "roll_spread_deg": round(self._roll_spread_units * geo.roll_scale, 1),
        }
        self.created = time.strftime("%Y-%m-%d %H:%M")
        return self.report

    def _fit_pan_scale(self, samples: list[Sample]) -> None:
        """The base servo's degrees per count is not certain (see kinematics.py): take the value
        that lets the homography predict left-out points best."""
        px = np.array([[s.u, s.v] for s in samples], np.float64)
        scores = []
        for scale in np.arange(0.6, 1.001, 0.025):
            geo = ArmGeometry.from_dict({**self.geometry, "pan_scale": float(scale)})
            xy = np.array([[(p := forward(s.joints, geo)).x, p.y] for s in samples])
            errs = []
            for i in range(len(samples)):
                keep = [j for j in range(len(samples)) if j != i]
                H, _ = cv2.findHomography(px[keep], xy[keep], 0)
                errs.append(np.linalg.norm(cv2.perspectiveTransform(px[None, i : i + 1], H)[0, 0] - xy[i]))
            scores.append((float(np.median(errs)), float(scale)))
        best = min(scores)
        default = min(scores, key=lambda e: abs(e[1] - ArmGeometry().pan_scale))
        # Keep the firmware's value unless another one is clearly better.
        chosen = best if best[0] < 0.8 * default[0] else default
        self.geometry = {**self.geometry, "pan_scale": chosen[1]}
        self._pan_scores = [(round(e * 1000, 1), round(sc, 3)) for e, sc in scores]

    def _fit_roll(self, samples: list[Sample], poses) -> None:
        geo = self.geo
        rolls = np.array([s.joints[4] for s in samples])
        self.roll_zero = float(np.median(rolls))
        self.roll_fitted = False
        period = 90.0 / geo.roll_scale  # roll units for a quarter turn of the fingers
        best = None
        for sign in (1.0, -1.0):
            zeros = []
            for s in samples:
                rel = self.yaw_of_box(s.box) + s.joints[0] * geo.pan_scale
                zeros.append(s.joints[4] - sign * rel / geo.roll_scale)
            mean = _circ_mean(zeros, period)
            spread = float(np.sqrt(np.mean([_circ_diff(zv, mean, period) ** 2 for zv in zeros])))
            if best is None or spread < best[0]:
                best = (spread, sign, mean)
        spread, sign, mean = best
        # Bring the zero into the roll range, next to where the person usually held it.
        while mean - self.roll_zero > period / 2:
            mean -= period
        while self.roll_zero - mean > period / 2:
            mean += period
        if spread * geo.roll_scale < 12.0:  # fingers within ~12 degrees of the cube's edges
            self.roll_zero, self.roll_sign, self.roll_fitted = float(mean), sign, True
        self._roll_spread_units = spread

    # ---------------------------------------------------------------- io
    def save(self, path: Path = DEFAULT_PATH) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        d = asdict(self)
        path.write_text(json.dumps(d, indent=1), encoding="utf-8")

    @classmethod
    def load(cls, path: Path = DEFAULT_PATH) -> SceneCalibration:
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


def _circ_mean(values, period: float) -> float:
    a = np.radians(np.asarray(values) * 360.0 / period)
    return float(np.degrees(math.atan2(np.sin(a).mean(), np.cos(a).mean())) * period / 360.0) % period


def _circ_diff(a: float, b: float, period: float) -> float:
    return (a - b + period / 2) % period - period / 2
