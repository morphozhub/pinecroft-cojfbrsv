from __future__ import annotations

import io
from dataclasses import dataclass
from fractions import Fraction

import numpy as np
from PIL import Image, ImageFilter

WORK = 512
EDGE_BAND = 12
FIT = 128
TILE = 256
ELEVATIONS = (0, 10, 20, 30, 40)
THETAS = tuple(0.0 for _ in ELEVATIONS)
PHIS = tuple(float(-elevation) for elevation in ELEVATIONS)
DARK_WEIGHT = 0.5


@dataclass(frozen=True)
class View:
    elevation: int
    fit: float
    gain: float


@dataclass(frozen=True)
class Tilt:
    share: float = 0.75
    floor: int = 10
    cap: int = 22
    low: float = 0.7
    fit_min: float = 0.5
    margin: float = 0.03


def _components(mask: np.ndarray) -> tuple[np.ndarray, int]:
    height, width = mask.shape
    parent: list[int] = []
    runs: list[tuple[int, int, int]] = []

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    previous: list[int] = []
    for y in range(height):
        edges = np.flatnonzero(np.diff(np.concatenate(([0], mask[y].astype(np.int8), [0]))))
        current = []
        k = 0
        for start, end in zip(edges[::2].tolist(), edges[1::2].tolist()):
            index = len(runs)
            runs.append((y, start, end))
            parent.append(index)
            while k < len(previous) and runs[previous[k]][2] <= start:
                k += 1
            j = k
            while j < len(previous) and runs[previous[j]][1] < end:
                a, b = find(index), find(previous[j])
                if a != b:
                    parent[max(a, b)] = min(a, b)
                j += 1
            current.append(index)
        previous = current
    labels = np.zeros((height, width), dtype=np.int32)
    roots: dict[int, int] = {}
    for index, (y, start, end) in enumerate(runs):
        labels[y, start:end] = roots.setdefault(find(index), len(roots) + 1)
    return labels, len(roots)


def _grow(mask: np.ndarray, size: int) -> np.ndarray:
    return np.asarray(Image.fromarray(mask.astype(np.uint8) * 255).filter(ImageFilter.MaxFilter(size))) > 127


def _shrink(mask: np.ndarray, size: int) -> np.ndarray:
    return np.asarray(Image.fromarray(mask.astype(np.uint8) * 255).filter(ImageFilter.MinFilter(size))) > 127


def _solve(matrix: list[list[int]], right: list[int]) -> list[float]:
    size = len(matrix)
    rows = [[Fraction(value) for value in row] + [Fraction(value)] for row, value in zip(matrix, right, strict=True)]
    for column in range(size):
        pivot = next((row for row in range(column, size) if rows[row][column] != 0), None)
        if pivot is None:
            return [0.0] * size
        rows[column], rows[pivot] = rows[pivot], rows[column]
        lead = rows[column][column]
        rows[column] = [value / lead for value in rows[column]]
        for row in range(size):
            factor = rows[row][column]
            if row != column and factor != 0:
                rows[row] = [a - factor * b for a, b in zip(rows[row], rows[column], strict=True)]
    return [float(rows[row][size]) for row in range(size)]


def _background(rgb: np.ndarray) -> tuple[np.ndarray, float]:
    height, width = rgb.shape[:2]
    ys, xs = np.mgrid[0:height, 0:width].astype(np.int64)
    u, v = 2 * xs - width, 2 * ys - height
    terms = [np.ones_like(u), u, v, u * u, v * v, u * v]
    ring = np.zeros((height, width), bool)
    ring[:EDGE_BAND] = ring[-EDGE_BAND:] = True
    ring[:, :EDGE_BAND] = ring[:, -EDGE_BAND:] = True
    columns = [term[ring] for term in terms]
    values = rgb[ring].astype(np.int64)
    keep = np.ones(len(values), bool)
    error = np.zeros(len(values))
    plane = np.zeros(rgb.shape)
    for _ in range(4):
        kept = [column[keep] for column in columns]
        matrix = [[int((a * b).sum()) for b in kept] for a in kept]
        for channel in range(3):
            goal = values[keep, channel]
            weights = _solve(matrix, [int((a * goal).sum()) for a in kept])
            surface = np.zeros((height, width))
            for weight, term in zip(weights, terms, strict=True):
                surface = surface + weight * term
            plane[..., channel] = surface
        error = np.abs(plane[ring] - values).max(axis=1)
        keep = error <= max(4.0, 3.0 * float(np.median(error[keep])))
    return plane, float(np.median(error[keep]))


def _gradient(rgb: np.ndarray) -> np.ndarray:
    soft = np.asarray(Image.fromarray(rgb.astype(np.uint8)).filter(ImageFilter.GaussianBlur(0.8))).astype(np.int32)
    gx = np.zeros(soft.shape[:2], np.int32)
    gy = np.zeros(soft.shape[:2], np.int32)
    gx[:, 1:-1] = np.abs(soft[:, 2:] - soft[:, :-2]).max(axis=-1)
    gy[1:-1] = np.abs(soft[2:] - soft[:-2]).max(axis=-1)
    return np.maximum(gx, gy) / 2


def photo_mask(photo: bytes) -> tuple[np.ndarray, np.ndarray] | None:
    image = Image.open(io.BytesIO(photo)).convert("RGB")
    scale = WORK / max(image.size)
    image = image.resize((max(64, round(image.width * scale)), max(64, round(image.height * scale))), Image.Resampling.BOX)
    rgb = np.asarray(image).astype(np.int64)
    plane, noise = _background(rgb)
    difference = np.abs(rgb - plane).max(axis=-1)
    light, base = rgb.sum(axis=-1) / 3, plane.sum(axis=-1) / 3
    tint = np.abs((rgb - light[..., None]) - (plane - base[..., None])).max(axis=-1)
    grad = _gradient(rgb)
    edge = max(3.0, 4.0 * max(noise, 1.0))
    near = difference <= max(5.0, 5.0 * noise)
    shadow = (light < base) & (light > 0.35 * base) & (tint <= 8.0)
    barrier = _grow(grad >= 2.5 * edge, 3)
    labels, _ = _components((grad < edge) & (near | shadow) & ~barrier)
    rim = np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))
    outside = np.isin(labels, rim[rim > 0])
    outside = (_grow(outside, 3) & (near | shadow) & (grad < 2.5 * edge)) | outside
    labels, count = _components(_shrink(_grow(~outside, 3), 3))
    if count == 0:
        return None
    sizes = np.bincount(labels.ravel(), minlength=count + 1)
    sizes[0] = 0
    mask = np.isin(labels, np.flatnonzero(25 * sizes >= sizes.max()))
    ring = np.zeros_like(mask)
    ring[:6] = ring[-6:] = True
    ring[:, :6] = ring[:, -6:] = True
    if mask.sum() < 400 or mask[ring].mean() > 0.15:
        return None
    return rgb, mask


def _fitted(rgb: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    total = int(mask.sum())
    if total < 30:
        return None
    ys, xs = np.nonzero(mask)
    cx, cy = int(xs.sum()) / total, int(ys.sum()) / total
    step = float(np.sqrt(total / (0.18 * FIT * FIT)))
    offsets = (np.arange(FIT) + 0.5 - FIT / 2) * step
    sx, sy = np.floor(cx + 0.5 + offsets).astype(int), np.floor(cy + 0.5 + offsets).astype(int)
    inside = ((sx >= 0) & (sx < mask.shape[1]))[None, :] & ((sy >= 0) & (sy < mask.shape[0]))[:, None]
    rows, columns = np.clip(sy, 0, mask.shape[0] - 1)[:, None], np.clip(sx, 0, mask.shape[1] - 1)[None, :]
    shown = mask[rows, columns] & inside
    light = rgb[rows, columns].sum(axis=-1)
    dark = shown & (light < np.median(light[shown])) if shown.any() else shown
    return shown, dark


def _overlap(a: np.ndarray, b: np.ndarray) -> float:
    union = int((a | b).sum())
    return int((a & b).sum()) / union if union else 0.0


def tiles(grid: bytes) -> list[np.ndarray]:
    image = np.asarray(Image.open(io.BytesIO(grid)).convert("RGB")).astype(np.int64)
    columns = int(np.ceil(np.sqrt(len(ELEVATIONS))))
    side = image.shape[1] // columns
    return [image[(i // columns) * side:(i // columns + 1) * side, (i % columns) * side:(i % columns + 1) * side]
            for i in range(len(ELEVATIONS))]


def photo_view(photo: bytes, grid: bytes) -> View | None:
    target = photo_mask(photo)
    goal = _fitted(*target) if target is not None else None
    if goal is None:
        return None
    scores, fits = [], []
    for tile in tiles(grid):
        shown = _fitted(tile, (tile < 250).any(axis=-1))
        fit = _overlap(shown[0], goal[0]) if shown is not None else 0.0
        inner = _overlap(shown[1], goal[1]) if shown is not None else 0.0
        fits.append(fit)
        scores.append(round(fit + DARK_WEIGHT * inner, 4))
    best = max(range(len(ELEVATIONS)), key=lambda i: (scores[i], -i))
    return View(ELEVATIONS[best], fits[best], round(scores[best] - scores[0], 4))


def tilt_angle(rule: Tilt, photo: bytes, grid: bytes) -> int:
    view = photo_view(photo, grid)
    if view is None or view.fit < rule.fit_min or view.gain < rule.margin or view.elevation < rule.floor:
        return 0
    return min(rule.cap, round(rule.share * view.elevation))
