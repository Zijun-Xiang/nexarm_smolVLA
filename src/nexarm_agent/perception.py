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
    cube_min_area: int = 250
    cube_min_fill: float = 0.5  # blob area / its fitted rectangle: a cube or a stack is compact
    cube_max_area: int = 6000  # two or three touching cubes still count as one blob
    # Picture of the scene without cubes (arm parked), taken at calibration. When given, a blob only
    # counts if most of it differs from this picture: the mat border and the table never do.
    background: np.ndarray | None = None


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
    # A shadow next to a cube is darker than the mat with the same colour: not a cube.
    bright = ((lighter | chroma) & (region > 0) & ~shadow_mask(img, bg)).astype(np.uint8) * 255
    bright = cv2.morphologyEx(bright, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    bright = cv2.morphologyEx(bright, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(bright, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    changed = change_mask(img, p.background) if p.background is not None else None
    cubes: list[Cube] = []
    for c in contours:
        area = cv2.contourArea(c)
        if not p.cube_min_area <= area <= p.cube_max_area:
            continue
        if area / max(cv2.minAreaRect(c)[1][0] * cv2.minAreaRect(c)[1][1], 1.0) < p.cube_min_fill:
            continue  # a thin edge or a streak (mat border, shadow edge), not a cube
        blob = np.zeros(img.shape[:2], np.uint8)
        cv2.drawContours(blob, [c], -1, 255, -1)
        if changed is not None and cv2.mean(changed, mask=blob)[0] < 0.5 * 255:
            continue  # part of the empty scene (mat border, table), not a cube
        m = cv2.moments(c)
        u, v = m["m10"] / m["m00"], m["m01"] / m["m00"]
        (cu, cv_), (w, h), ang = cv2.minAreaRect(c)
        box = cv2.boxPoints(((cu, cv_), (w, h), ang)).tolist()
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


def match_exposure(ref: np.ndarray, img: np.ndarray) -> np.ndarray:
    """`ref` scaled per colour channel so its brightness and white balance match `img`.

    Most of the picture does not change between two shots, so the median ratio per channel is the
    camera's exposure / white-balance drift; scaling it away stops the whole scene from "changing".
    """
    r = ref.astype(np.float32) + 1.0
    i = img.astype(np.float32) + 1.0
    ok = (ref.max(axis=2) < 250) & (img.max(axis=2) < 250) & (ref.min(axis=2) > 10)
    gain = np.median(i[ok] / r[ok], axis=0) if ok.sum() > 1000 else np.ones(3, np.float32)
    return np.clip(r * gain - 1.0, 0, 255).astype(np.uint8)


def shadow_mask(img: np.ndarray, ref: np.ndarray, darkest: float = 0.35, lightest: float = 0.92,
                spread: float = 0.12) -> np.ndarray:
    """Pixels that only got darker, with the same colour: a shadow falling on the background.

    In a shadow every channel drops by about the same factor (less light, same surface), while an
    object put there has its own colour, so the channel ratios differ.
    """
    ratio = (cv2.GaussianBlur(img, (5, 5), 0).astype(np.float32) + 1.0) / (
        cv2.GaussianBlur(ref, (5, 5), 0).astype(np.float32) + 1.0)
    lo, hi = ratio.min(axis=2), ratio.max(axis=2)
    return (lo >= darkest) & (hi <= lightest) & (hi - lo <= spread)


def glare_mask(img: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Pixels blown out to white in both pictures (a lamp reflection that stayed): nothing to compare.

    Only where both are blown: a bright cube top can itself be near white, so blown pixels in the
    new picture alone must still count.
    """
    def blown(x: np.ndarray) -> np.ndarray:
        hsv = cv2.cvtColor(x, cv2.COLOR_BGR2HSV)
        return (hsv[..., 2] >= 250) & (hsv[..., 1] <= 25)
    return blown(img) & blown(ref)


def change_mask(img: np.ndarray, ref: np.ndarray, lighter: float = 25.0, chroma: float = 15.0) -> np.ndarray:
    """What is really new in `img` compared with `ref`: exposure drift, shadows and glare removed."""
    ref = match_exposure(ref, img)
    lab = cv2.cvtColor(cv2.GaussianBlur(img, (5, 5), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
    lab0 = cv2.cvtColor(cv2.GaussianBlur(ref, (5, 5), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
    new = (lab[..., 0] - lab0[..., 0] > lighter) | (np.linalg.norm(lab[..., 1:] - lab0[..., 1:], axis=2) > chroma)
    new &= ~shadow_mask(img, ref) & ~glare_mask(img, ref)
    mask = new.astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))


def cube_like(contour: np.ndarray, min_area: float = 300, max_area: float = 2500,
              min_fill: float = 0.55, max_aspect: float = 1.8) -> bool:
    """Cube sized and roughly square from above (a shadow streak or a reflection usually is not)."""
    area = cv2.contourArea(contour)
    if not min_area <= area <= max_area:
        return False
    w, h = cv2.minAreaRect(contour)[1]
    return area / max(w * h, 1.0) >= min_fill and max(w, h) / max(min(w, h), 1.0) <= max_aspect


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


# Mean pixel value of the top camera in the teleoperated demonstrations (data/nexarm_stack_cubes).
DEMO_BRIGHTNESS = 161.0


class Camera:
    """A camera read continuously in a background thread, so that `latest()` is always fresh."""

    def __init__(self, index: int, width: int = 640, height: int = 480, backend: int = cv2.CAP_DSHOW,
                 lock_exposure: bool = True):
        self.cap = cv2.VideoCapture(index, backend)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        if not self.cap.isOpened():
            raise RuntimeError(f"Camera {index} did not open")
        self._frame: np.ndarray | None = None
        self.gain = 1.0  # digital gain applied to every frame (see lock_exposure)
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
        self.locked = self.lock_exposure() if lock_exposure else {}

    # Longest exposure that still gives 30 frames a second (DirectShow steps: 2**e seconds).
    LONGEST_EXPOSURE = -5

    def lock_exposure(self, warmup: float = 1.5, target_mean: float | None = DEMO_BRIGHTNESS) -> dict:
        """Freeze exposure and white balance so the picture stops brightening and darkening.

        With auto exposure on, the picture changes as the arm moves through the view, and a
        picture-to-picture comparison sees the whole scene change. With `target_mean` (by default
        the brightness of the teleoperated demonstrations, so recorded episodes look like the
        training data) the exposure is the longest one that keeps 30 frames a second, and what is
        still missing is made up by a fixed digital gain. Longer exposures would be brighter but
        slow the camera down (2**-2 s is only 4 frames a second). Returns what was set.
        """
        time.sleep(warmup)
        exposure = self.cap.get(cv2.CAP_PROP_EXPOSURE)
        wb = self.cap.get(cv2.CAP_PROP_WB_TEMPERATURE)
        done: dict = {}
        if wb > 0 and self.cap.set(cv2.CAP_PROP_AUTO_WB, 0):
            self.cap.set(cv2.CAP_PROP_WB_TEMPERATURE, wb)
            done["white_balance"] = wb
        if not self.cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25):  # DirectShow: 0.25 manual, 0.75 auto
            return done
        if target_mean is not None:
            exposure = self.LONGEST_EXPOSURE
        self.cap.set(cv2.CAP_PROP_EXPOSURE, exposure)
        time.sleep(1.2)  # the sensor takes about a second to show the new exposure
        done["exposure"] = exposure
        if target_mean is not None:
            for _ in range(3):  # bright parts clip, so the gain is refined on the gained picture
                time.sleep(0.15)
                now = float(self.current().mean())
                self.gain = float(np.clip(self.gain * target_mean / max(now, 1.0), 1.0, 4.0))
            done["gain"] = round(self.gain, 2)
        time.sleep(0.2)
        done["brightness"] = round(float(self.latest(settle=0.1).mean()))
        return done

    def _run(self) -> None:
        while not self._stop:
            ok, frame = self.cap.read()
            if ok:
                if self.gain != 1.0:
                    frame = cv2.convertScaleAbs(frame, alpha=self.gain)
                with self._lock:
                    self._frame, self._t = frame, time.time()
            else:
                time.sleep(0.01)

    def current(self) -> np.ndarray:
        """The newest frame, without waiting for the next one (for recording at the control rate)."""
        with self._lock:
            return self._frame.copy()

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

    def current(self) -> np.ndarray:
        return self.img.copy()

    def close(self) -> None:
        pass
