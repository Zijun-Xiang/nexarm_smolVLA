"""Top camera: grabbing frames and finding the cubes on the black mat.

The cubes are found with plain colour thresholds, not by the language model: the mat is dark
and the cubes are bright, so everything bright inside the mat is a candidate. Each candidate
gets a number that is drawn on the picture; the planner refers to cubes by these numbers
("set of marks"), and the skills use the exact pixel position and orientation measured here.
"""

from __future__ import annotations

import threading
import time
from dataclasses import asdict, dataclass, field

import cv2
import numpy as np

COLOR_NAMES = [  # hue ranges on OpenCV's 0..180 scale
    (0, 8, "red"), (8, 22, "orange"), (22, 35, "yellow"), (35, 80, "green"),
    (80, 100, "cyan"), (100, 130, "blue"), (130, 160, "purple"), (160, 180, "red"),
]


@dataclass
class Cube:
    id: int
    u: float  # pixel column of the blob centre
    v: float  # pixel row
    area: float  # pixels
    angle: float  # edge direction in the image, degrees in [0, 90)
    color: str
    hsv: tuple[int, int, int]
    box: list[list[float]]  # 4 corners of the fitted rectangle (pixels)

    def summary(self) -> dict:
        d = asdict(self)
        d.pop("box")
        d["u"], d["v"], d["area"], d["angle"] = round(self.u), round(self.v), round(self.area), round(self.angle)
        return d


@dataclass
class DetectParams:
    # Region of the picture where cubes are looked for (pixel polygon): the part of the mat the
    # arm can reach, without the arm bases. Set by the scene calibration.
    workspace: list[tuple[int, int]] = field(
        default_factory=lambda: [(235, 172), (450, 162), (492, 200), (518, 470), (160, 470), (208, 255)]
    )
    # A cube is this much lighter (Lab L) than the mat around it, or this much more colourful.
    # Compared with the local background, so the lamp's bright spot on the mat does not count.
    cube_lighter: float = 28.0
    cube_chroma: float = 16.0
    background_px: int = 81  # window for the local background, about twice a cube stack
    cube_min_area: int = 150
    cube_max_area: int = 6000  # two or three touching cubes still count as one blob


def workspace_mask(shape: tuple[int, ...], p: DetectParams) -> np.ndarray:
    mask = np.zeros(shape[:2], np.uint8)
    cv2.fillPoly(mask, [np.int32(p.workspace)], 255)
    return mask


def detect_cubes(img: np.ndarray, p: DetectParams | None = None) -> list[Cube]:
    """Blobs inside the workspace that are lighter or more colourful than the mat around them."""
    p = p or DetectParams()
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    small = cv2.resize(img, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    k = (p.background_px // 2) | 1
    bg = cv2.resize(cv2.medianBlur(small, k), (img.shape[1], img.shape[0]), interpolation=cv2.INTER_LINEAR)
    lab = cv2.cvtColor(cv2.GaussianBlur(img, (5, 5), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
    lab_bg = cv2.cvtColor(bg, cv2.COLOR_BGR2LAB).astype(np.float32)
    lighter = lab[..., 0] - lab_bg[..., 0] > p.cube_lighter
    chroma = np.linalg.norm(lab[..., 1:] - lab_bg[..., 1:], axis=2) > p.cube_chroma
    region = workspace_mask(img.shape, p)
    bright = ((lighter | chroma) & (region > 0)).astype(np.uint8) * 255
    bright = cv2.morphologyEx(bright, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    bright = cv2.morphologyEx(bright, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(bright, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cubes: list[Cube] = []
    for c in contours:
        area = cv2.contourArea(c)
        if not p.cube_min_area <= area <= p.cube_max_area:
            continue
        m = cv2.moments(c)
        u, v = m["m10"] / m["m00"], m["m01"] / m["m00"]
        (cu, cv_), (w, h), ang = cv2.minAreaRect(c)
        box = cv2.boxPoints(((cu, cv_), (w, h), ang)).tolist()
        blob = np.zeros(img.shape[:2], np.uint8)
        cv2.drawContours(blob, [c], -1, 255, -1)
        # Colour: the median over the brightest half of the blob (the top face, not the sides).
        pix = hsv[blob > 0]
        top = pix[pix[:, 2] >= np.median(pix[:, 2])]
        hue, sat, val = (int(x) for x in np.median(top, axis=0))
        cubes.append(Cube(0, u, v, area, ang % 90.0, _color_name(hue, sat, val), (hue, sat, val), box))
    # Number them in rows from the top of the picture, left to right, so the labels read easily.
    cubes.sort(key=lambda c: (round(c.v / 40), c.u))
    for i, c in enumerate(cubes, start=1):
        c.id = i
    return cubes


def _color_name(h: int, s: int, v: int) -> str:
    if s < 15:
        return "white" if v > 170 else "grey"
    for lo, hi, name in COLOR_NAMES:
        if lo <= h < hi:
            return name
    return "unknown"


def annotate(img: np.ndarray, cubes: list[Cube], extra: list[tuple[float, float, str]] | None = None) -> np.ndarray:
    """Draw each cube's number next to it."""
    out = img.copy()
    for c in cubes:
        cv2.polylines(out, [np.int32(c.box)], True, (255, 255, 255), 1)
        org = (int(c.u) + 14, int(c.v) - 10)
        cv2.putText(out, str(c.id), org, cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(out, str(c.id), org, cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)
        cv2.circle(out, (int(c.u), int(c.v)), 2, (0, 0, 255), -1)
    for u, v, text in extra or []:
        cv2.drawMarker(out, (int(u), int(v)), (0, 0, 255), cv2.MARKER_CROSS, 14, 2)
        cv2.putText(out, text, (int(u) + 8, int(v) + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1, cv2.LINE_AA)
    return out


class Camera:
    """A camera read continuously in a background thread, so that `latest()` is always fresh."""

    def __init__(self, index: int, width: int = 640, height: int = 480, backend: int = cv2.CAP_DSHOW):
        self.cap = cv2.VideoCapture(index, backend)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        if not self.cap.isOpened():
            raise RuntimeError(f"Camera {index} did not open")
        self._frame: np.ndarray | None = None
        self._t = 0.0
        self._lock = threading.Lock()
        self._stop = False
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        t_end = time.time() + 5
        while self._frame is None and time.time() < t_end:
            time.sleep(0.05)
        if self._frame is None:
            raise RuntimeError(f"Camera {index} gave no picture")

    def _run(self) -> None:
        while not self._stop:
            ok, frame = self.cap.read()
            if ok:
                with self._lock:
                    self._frame, self._t = frame, time.time()
            else:
                time.sleep(0.01)

    def latest(self, settle: float = 0.0) -> np.ndarray:
        """Newest frame; with ``settle`` wait until a frame taken at least that much later arrives."""
        t0 = time.time() + settle
        while True:
            with self._lock:
                if self._frame is not None and self._t >= t0:
                    return self._frame.copy()
            time.sleep(0.01)

    def close(self) -> None:
        self._stop = True
        self._thread.join(timeout=1)
        self.cap.release()


def find_camera_index(usb_id: str) -> int:
    """OpenCV index of the camera whose device path contains ``usb_id`` (see scripts/find_cameras.py)."""
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[2] / "scripts" / "find_cameras.py"
    spec = importlib.util.spec_from_file_location("find_cameras", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    hits = [i for i, (_, p) in enumerate(mod.list_cameras()) if usb_id.lower() in p]
    if len(hits) != 1:
        raise RuntimeError(f"Camera '{usb_id}' {'not found' if not hits else 'matches several cameras'}")
    return hits[0]


class ImageCamera:
    """Stands in for a camera with a saved picture (dry runs and tests)."""

    def __init__(self, path: str):
        self.img = cv2.imread(str(path))
        if self.img is None:
            raise FileNotFoundError(path)

    def latest(self, settle: float = 0.0) -> np.ndarray:
        return self.img.copy()

    def close(self) -> None:
        pass
