"""Image quality checks and ABCD lesion features with OpenCV.

Everything here is plain, deterministic image processing. The vision agent
reads these numbers; it never sees raw pixels.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict

import cv2
import numpy as np

MAX_SIDE = 384

# Reference colours used in dermoscopy colour counting (the "C" in ABCD), as RGB.
DERM_COLOURS = {
    "white": (232, 226, 220),
    "red": (196, 72, 64),
    "light brown": (176, 122, 78),
    "dark brown": (92, 56, 34),
    "blue-grey": (104, 116, 146),
    "black": (32, 24, 22),
}
COLOUR_SHARE_MIN = 0.05
IRREGULAR_BORDER = 1.10  # perimeter² / (4π·area): 1.0 is a perfect circle


@dataclass
class VisionResult:
    passed: bool
    reason: str = ""
    blur_score: float = 0.0
    brightness: float = 0.0
    asymmetry: float = 0.0
    border_index: float = 0.0
    border_irregular: bool = False
    colours: list[str] = field(default_factory=list)
    redness: float = 0.0
    contrast: float = 0.0
    lesion_area_pct: float = 0.0
    contour: list[list[float]] = field(default_factory=list)

    @property
    def colour_count(self) -> int:
        return len(self.colours)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["colour_count"] = self.colour_count
        return d


def decode_image(data: bytes) -> np.ndarray | None:
    arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        return None
    h, w = img.shape[:2]
    scale = MAX_SIDE / max(h, w)
    if scale < 1:
        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    return img


def _segment(gray: np.ndarray) -> np.ndarray | None:
    """Return a filled mask of the lesion: the dark region nearest the image centre."""
    h, w = gray.shape
    blur = cv2.GaussianBlur(gray, (7, 7), 0)
    _, th = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    th = cv2.morphologyEx(th, cv2.MORPH_OPEN, k, iterations=2)
    th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, k, iterations=2)
    contours, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    best, best_score = None, -1.0
    cx, cy = w / 2, h / 2
    for c in contours:
        area = cv2.contourArea(c)
        if area < 0.005 * h * w or area > 0.85 * h * w:
            continue
        m = cv2.moments(c)
        mx, my = m["m10"] / m["m00"], m["m01"] / m["m00"]
        dist = np.hypot(mx - cx, my - cy) / np.hypot(cx, cy)
        score = area * (1.0 - 0.8 * dist)
        if score > best_score:
            best, best_score = c, score
    if best is None:
        return None
    mask = np.zeros_like(gray)
    cv2.drawContours(mask, [best], -1, 255, thickness=cv2.FILLED)
    return mask


def _asymmetry(mask: np.ndarray) -> float:
    """Mean area mismatch when the lesion is folded along its two principal axes (0 = symmetric)."""
    m = cv2.moments(mask, binaryImage=True)
    if m["m00"] == 0:
        return 0.0
    cx, cy = m["m10"] / m["m00"], m["m01"] / m["m00"]
    angle = 0.5 * np.degrees(np.arctan2(2 * m["mu11"], m["mu20"] - m["mu02"]))
    h, w = mask.shape
    size = int(np.hypot(h, w)) + 2
    M = cv2.getRotationMatrix2D((cx, cy), angle, 1.0)
    M[0, 2] += size / 2 - cx
    M[1, 2] += size / 2 - cy
    rot = cv2.warpAffine(mask, M, (size, size), flags=cv2.INTER_NEAREST) > 0
    area = rot.sum()
    if area == 0:
        return 0.0
    h_flip = np.logical_xor(rot, rot[:, ::-1]).sum() / area
    v_flip = np.logical_xor(rot, rot[::-1, :]).sum() / area
    return float(round((h_flip + v_flip) / 2, 3))


def _colours(img_rgb: np.ndarray, mask: np.ndarray) -> list[str]:
    px = img_rgb[mask > 0].reshape(-1, 1, 3).astype(np.uint8)
    if len(px) == 0:
        return []
    lab = cv2.cvtColor(px, cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.float32)
    names = list(DERM_COLOURS)
    ref = np.array([DERM_COLOURS[n] for n in names], dtype=np.uint8).reshape(-1, 1, 3)
    ref_lab = cv2.cvtColor(ref, cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.float32)
    d = np.linalg.norm(lab[:, None, :] - ref_lab[None, :, :], axis=2)
    nearest = d.argmin(axis=1)
    shares = np.bincount(nearest, minlength=len(names)) / len(nearest)
    return [names[i] for i in np.argsort(-shares) if shares[i] >= COLOUR_SHARE_MIN]


def analyze(img: np.ndarray) -> VisionResult:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    brightness = float(gray.mean())
    base = dict(blur_score=round(blur_score, 1), brightness=round(brightness, 1))

    if blur_score < 40.0:
        return VisionResult(False, f"The photo looks blurry (sharpness {blur_score:.0f}, need 40 or more). Hold steady, tap to focus and retake.", **base)
    if brightness < 35.0:
        return VisionResult(False, f"The photo is too dark ({brightness:.0f}/255). Retake in daylight or brighter light.", **base)
    if brightness > 230.0:
        return VisionResult(False, f"The photo is overexposed ({brightness:.0f}/255). Turn off the flash and avoid glare.", **base)

    mask = _segment(gray)
    if mask is None:
        return VisionResult(False, "No clear lesion was found. Centre the spot in the frame, fill about a third of it, and retake.", **base)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(c)
    smooth = cv2.approxPolyDP(c, 1.0, True)
    perimeter = cv2.arcLength(smooth, True)
    border_index = float(perimeter ** 2 / (4 * np.pi * area)) if area else 0.0

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    ring = cv2.dilate(mask, np.ones((25, 25), np.uint8)) - cv2.dilate(mask, np.ones((9, 9), np.uint8))
    lesion_lab = lab[mask > 0].mean(axis=0)
    skin_lab = lab[ring > 0].mean(axis=0) if ring.any() else lab.reshape(-1, 3).mean(axis=0)

    h, w = gray.shape
    simple = cv2.approxPolyDP(c, 2.0, True).reshape(-1, 2)
    contour = [[round(float(x) / w, 4), round(float(y) / h, 4)] for x, y in simple]

    return VisionResult(
        passed=True,
        asymmetry=_asymmetry(mask),
        border_index=round(border_index, 3),
        border_irregular=border_index > IRREGULAR_BORDER,
        colours=_colours(img_rgb, mask),
        redness=round(float(lesion_lab[1] - skin_lab[1]), 1),
        contrast=round(float(skin_lab[0] - lesion_lab[0]), 1),
        lesion_area_pct=round(100 * area / (h * w), 1),
        contour=contour,
        **base,
    )
