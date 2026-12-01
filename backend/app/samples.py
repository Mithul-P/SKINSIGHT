"""Synthetic lesion photos for the demo.

These are generated, not real patient images, so the public demo carries no
medical photos and no dataset licence questions. They are drawn to show the
ABCD features clearly (shape, border, colours) on a skin-like background.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np


@dataclass(frozen=True)
class LesionSpec:
    seed: int
    radius: float = 0.2          # fraction of the image side
    irregular: float = 0.05      # border wobble
    lopsided: float = 0.0        # low-frequency asymmetry
    core: tuple = (70, 42, 28)   # RGB at the centre
    edge: tuple = (130, 86, 58)  # RGB at the rim
    blotches: tuple = ()         # extra RGB patches inside the lesion
    skin: tuple = (226, 176, 146)
    redness: float = 0.0         # pink halo strength


SAMPLES = {
    "even-mole": {
        "title": "Even mole",
        "description": "Small, round and evenly brown. The kind of spot most people have several of.",
        "diameter_mm": 4.2,
        "spec": LesionSpec(seed=11, radius=0.16, irregular=0.025, core=(92, 58, 38), edge=(128, 84, 56)),
    },
    "uneven-edge": {
        "title": "Uneven edge",
        "description": "A bit wider than a pencil eraser, with a notched border and two shades of brown.",
        "diameter_mm": 6.5,
        "spec": LesionSpec(seed=23, radius=0.21, irregular=0.17, lopsided=0.14, core=(58, 34, 22), edge=(140, 92, 60), blotches=((84, 52, 32),)),
    },
    "several-colours": {
        "title": "Several colours",
        "description": "Large and lopsided, with black, brown and blue-grey areas. The ABCD warning signs together.",
        "diameter_mm": 8.1,
        "spec": LesionSpec(seed=37, radius=0.25, irregular=0.24, lopsided=0.3, core=(34, 26, 24), edge=(150, 100, 66), blotches=((102, 114, 146), (90, 54, 32))),
    },
    "pink-bump": {
        "title": "Pink bump",
        "description": "A pinkish, pearly spot with a red rim. Colour, not darkness, is what stands out here.",
        "diameter_mm": 5.4,
        "spec": LesionSpec(seed=41, radius=0.17, irregular=0.05, core=(214, 150, 146), edge=(190, 88, 80), blotches=((232, 214, 210),), redness=0.6),
    },
}


def _blob(rng: np.random.Generator, size: int, cx: float, cy: float, r: float, irregular: float, lopsided: float) -> np.ndarray:
    theta = np.linspace(0, 2 * np.pi, 360, endpoint=False)
    rad = np.ones_like(theta)
    rad += lopsided * np.cos(theta + rng.uniform(0, 2 * np.pi))
    for k in range(2, 9):
        rad += irregular * rng.uniform(0.3, 1.0) / (k ** 0.6) * np.sin(k * theta + rng.uniform(0, 2 * np.pi))
    pts = np.stack([cx + r * rad * np.cos(theta), cy + r * rad * np.sin(theta)], axis=1) * size
    mask = np.zeros((size, size), np.uint8)
    cv2.fillPoly(mask, [pts.astype(np.int32)], 255)
    return mask


def render(spec: LesionSpec, size: int = 384) -> np.ndarray:
    """Return a BGR image of the lesion described by spec."""
    rng = np.random.default_rng(spec.seed)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) / size

    # Skin: base tone, soft lighting falloff, low-frequency mottling and fine texture.
    img = np.ones((size, size, 3), np.float32) * np.array(spec.skin, np.float32)
    light = 1.06 - 0.22 * ((xx - 0.45) ** 2 + (yy - 0.4) ** 2)
    img *= light[..., None]
    mottle = cv2.GaussianBlur(rng.normal(0, 1, (size, size)).astype(np.float32), (0, 0), 18)
    img += (mottle / (mottle.std() + 1e-6) * 4.0)[..., None]

    cx, cy = 0.5 + rng.uniform(-0.03, 0.03), 0.5 + rng.uniform(-0.03, 0.03)
    if spec.redness:
        halo = _blob(rng, size, cx, cy, spec.radius * 1.35, 0.04, 0.0).astype(np.float32) / 255
        halo = cv2.GaussianBlur(halo, (0, 0), size * 0.03)[..., None]
        img = img * (1 - 0.45 * spec.redness * halo) + np.array([205, 110, 110], np.float32) * 0.45 * spec.redness * halo

    mask = _blob(rng, size, cx, cy, spec.radius, spec.irregular, spec.lopsided).astype(np.float32) / 255
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / spec.radius
    t = np.clip(dist, 0, 1)[..., None]
    lesion = np.array(spec.core, np.float32) * (1 - t) + np.array(spec.edge, np.float32) * t
    for i, colour in enumerate(spec.blotches):
        ang = rng.uniform(0, 2 * np.pi)
        off = spec.radius * rng.uniform(0.25, 0.45)
        b = _blob(rng, size, cx + off * np.cos(ang), cy + off * np.sin(ang), spec.radius * rng.uniform(0.32, 0.45), 0.2, 0.15)
        b = cv2.GaussianBlur(b.astype(np.float32) / 255, (0, 0), 3)[..., None]
        lesion = lesion * (1 - 0.85 * b) + np.array(colour, np.float32) * 0.85 * b
    soft = cv2.GaussianBlur(mask, (0, 0), 1.6)[..., None]
    img = img * (1 - soft) + lesion * soft

    # Fine skin texture and sensor noise so the sharpness check behaves as on a phone photo.
    img += rng.normal(0, 5.0, img.shape).astype(np.float32)
    img = np.clip(img, 0, 255).astype(np.uint8)
    return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)


@lru_cache(maxsize=16)
def sample_png(sample_id: str) -> bytes:
    ok, buf = cv2.imencode(".png", render(SAMPLES[sample_id]["spec"]))
    assert ok
    return buf.tobytes()


def random_spec(rng: np.random.Generator) -> tuple[LesionSpec, float]:
    """A random plausible lesion and its diameter, for seeding demo history."""
    risk = rng.uniform()
    dark = rng.uniform(30, 90)
    blotches = []
    if risk > 0.55:
        blotches.append(tuple(int(v) for v in rng.choice([(102, 114, 146), (40, 30, 28), (88, 54, 32)])))
    if risk > 0.8:
        blotches.append((90, 56, 34))
    spec = LesionSpec(
        seed=int(rng.integers(1, 10_000)),
        radius=float(rng.uniform(0.13, 0.25)),
        irregular=float(0.02 + 0.15 * risk * rng.uniform(0.6, 1.0)),
        lopsided=float(0.2 * max(0.0, risk - 0.4) * rng.uniform(0.5, 1.0)),
        core=(int(dark), int(dark * 0.62), int(dark * 0.42)),
        edge=(int(dark + 70), int((dark + 70) * 0.66), int((dark + 70) * 0.45)),
        blotches=tuple(blotches),
        skin=tuple(int(v) for v in rng.choice([(232, 190, 160), (214, 160, 124), (184, 128, 92), (150, 100, 70)])),
    )
    diameter = round(float(3.0 + spec.radius * 22 + rng.normal(0, 0.6)), 1)
    return spec, max(2.0, diameter)
