"""Physical transforms. Public methods take XY in µm, never row/column arrays."""

from __future__ import annotations

from dataclasses import dataclass
import cv2
import numpy as np

from .common import require
from .xenium import Grid


def apply(matrix, xy):
    return np.asarray(xy) @ matrix[:, :2].T + matrix[:, 2]


def inverse(matrix):
    require(
        np.asarray(matrix).shape == (2, 3) and abs(np.linalg.det(matrix[:, :2])) > 0.05,
        "Degenerate affine",
    )
    return cv2.invertAffineTransform(np.asarray(matrix, dtype=np.float64))


def huber_affine(moving, fixed, initial, cutoff=2.0):
    """Robust Euclidean IRLS on paired physical landmarks. No intensity objective."""
    require(
        len(moving) >= 6 and np.isfinite(moving).all() and np.isfinite(fixed).all(),
        "Insufficient matches",
    )
    matrix = initial.copy()
    shift = moving.mean(0)
    x = np.c_[moving - shift, np.ones(len(moving))]
    for _ in range(12):
        err = np.linalg.norm(apply(matrix, moving) - fixed, axis=1)
        w = np.minimum(1.0, cutoff / np.maximum(err, 1e-9))
        w[err > 14.0] = 0
        require(np.sum(w > 0) >= 6, "Degenerate landmark support")
        sw = np.sqrt(w)[:, None]
        fit, _, rank, _ = np.linalg.lstsq(x * sw, fixed * sw, rcond=None)
        require(rank == 3, "Collinear control points")
        result = fit.T.copy()
        result[:, 2] -= result[:, :2] @ shift
        if np.max(abs(result - matrix)) < 1e-7:
            matrix = result
            break
        matrix = result
    require(
        np.sign(np.linalg.det(initial[:, :2])) == np.sign(np.linalg.det(matrix[:, :2])),
        "Orientation reversal",
    )
    return matrix


def grid_field(grid, xy, disp, sigma=150.0, step=32.0):
    """Smoothed local translations, deposited bilinearly on a regular physical lattice."""
    pad = int(np.ceil(3 * sigma / step)) + 2
    shape = tuple((np.ceil(np.array(grid.shape) * grid.pitch / step).astype(int) + 2 * pad + 2).tolist())
    origin = grid.origin - step * (pad + 0.5)
    lat = Grid(shape, step, *origin)
    indices = lat.pixel(xy)
    off = np.floor(indices).astype(int)
    frac = indices - off
    norm = np.linalg.norm(disp, axis=1)
    weight = np.minimum(1, 3.0 / np.maximum(norm, 0.1))
    weight[norm >= 12] = 0
    arrays = np.zeros(shape + (3,), np.float64)
    for a in [0, 1]:
        for b in [0, 1]:
            w = weight * (frac[:, 0] if a else 1 - frac[:, 0]) * (frac[:, 1] if b else 1 - frac[:, 1])
            np.add.at(arrays, (off[:, 1] + b, off[:, 0] + a), np.c_[disp * w[:, None], w])
    smooth = cv2.GaussianBlur(arrays, (0, 0), sigmaX=sigma / step, borderType=cv2.BORDER_CONSTANT)
    # One match worth of shrinkage toward identity where observations are sparse.
    prior = 1.0 / (2 * np.pi * (sigma / step) ** 2)
    out = smooth[:, :, :2] / (smooth[:, :, 2:] + prior)
    return lat, out.astype(np.float32)


def interpolate(lattice, field, xy):
    require(field.shape[:2] == tuple(lattice.shape), "Lattice mismatch")
    p = np.clip(lattice.pixel(xy), 0, np.asarray(lattice.shape[::-1]) - 1.00001)
    lo = np.floor(p).astype(np.int32)
    frac = p - lo
    x, y = lo[..., 0], lo[..., 1]
    u, v = frac[..., 0:1], frac[..., 1:2]
    return ((1 - u) * field[y, x] + u * field[y, x + 1]) * (1 - v) + (
        (1 - u) * field[y + 1, x] + u * field[y + 1, x + 1]
    ) * v


@dataclass
class Warp:
    """Forward A -> X satisfies F(a) + d(F(a)) = M(a)."""

    M: np.ndarray
    lattice: Grid | None = None
    field: np.ndarray | None = None

    def __post_init__(self):
        self.M = np.asarray(self.M, dtype=np.float64)
        self.inv = inverse(self.M)
        require((self.lattice is None) == (self.field is None), "Partial deformation")

    def residual(self, x):
        return (
            np.zeros_like(x, dtype=float)
            if self.lattice is None
            else interpolate(self.lattice, self.field, x)
        )

    def forward(self, a):
        linear = apply(self.M, a)
        if self.lattice is None:
            return linear
        x = linear
        for _ in range(15):
            nxt = linear - self.residual(x)
            if np.max(np.abs(nxt - x), initial=0.0) < 1.0e-7:
                return nxt
            x = nxt
        return x

    def backward(self, x):
        return apply(self.inv, np.asarray(x) + self.residual(x))

    def pixels(self, source, target, start, stop):
        """Absolute physical target centres to source pixel-centre indices in strips."""
        x = target.x0 + (np.arange(target.shape[1], dtype=np.float64) + 0.5) * target.pitch
        y = target.y0 + (np.arange(start, stop, dtype=np.float64) + 0.5) * target.pitch
        if self.lattice is None:
            u = x[None, :]
            v = y[:, None]
        else:
            l = self.lattice
            i = (x - l.x0) / l.pitch - 0.5
            j = (y - l.y0) / l.pitch - 0.5
            a, b = np.floor(i).astype(int), np.floor(j).astype(int)
            require(
                a.min() >= 0 and b.min() >= 0 and a.max() + 1 < l.shape[1] and b.max() + 1 < l.shape[0],
                "Outside warp",
            )
            fu, fv = i - a, j - b
            xinterp = (
                self.field[:, a, :] * (1 - fu)[None, :, None]
                + self.field[:, a + 1, :] * fu[None, :, None]
            )
            r = xinterp[b, :, :] * (1 - fv)[:, None, None] + xinterp[b + 1, :, :] * fv[:, None, None]
            u = x[None, :] + r[:, :, 0]
            v = y[:, None] + r[:, :, 1]
        mx = (self.inv[0, 0] * u + self.inv[0, 1] * v + self.inv[0, 2] - source.x0) / source.pitch - 0.5
        my = (self.inv[1, 0] * u + self.inv[1, 1] * v + self.inv[1, 2] - source.y0) / source.pitch - 0.5
        return mx.astype("float32"), my.astype("float32")

    def sample(self, src, source, target, labels=False, coverage=False):
        require(src.shape == tuple(source.shape), "Wrong source grid")
        require(max(*source.shape, *target.shape) < 32767, "OpenCV coordinate range")
        out = np.empty(target.shape, dtype=src.dtype)
        valid = np.zeros(target.shape, dtype=bool) if coverage else None
        for start in range(0, target.shape[0], 256):
            stop = min(target.shape[0], start + 256)
            x, y = self.pixels(source, target, start, stop)
            out[start:stop] = cv2.remap(
                src,
                x,
                y,
                interpolation=cv2.INTER_NEAREST if labels else cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0,
            )
            if coverage:
                valid[start:stop] = (
                    (x >= 0) & (y >= 0) & (x <= src.shape[1] - 1) & (y <= src.shape[0] - 1)
                )
        return (out, valid) if coverage else out

    def diagnostics(self, x):
        G = np.eye(2)[None, :, :]
        disp = np.zeros(1)
        if self.field is not None:
            # Check all four one-sided derivatives of every bilinear element.
            u = np.diff(self.field, axis=1) / self.lattice.pitch
            v = np.diff(self.field, axis=0) / self.lattice.pitch
            corner = [
                np.stack([i, j], axis=-1).reshape(-1, 2, 2)
                for i in (u[1:, :], u[:-1, :])
                for j in (v[:, 1:], v[:, :-1])
            ]
            G = G + np.concatenate(corner)
            disp = np.linalg.norm(self.field, axis=-1)
        linear_det = float(np.linalg.det(self.M[:, :2]))
        ratio = np.linalg.det(G)
        jac = np.abs(linear_det) / np.where(np.abs(ratio) < 1.0e-8, 1.0e-8, ratio)
        strain = float(np.linalg.svd(G - np.eye(2), compute_uv=False)[:, 0].max())
        affine_scale = np.linalg.svd(self.M[:, :2], compute_uv=False)
        a = self.backward(x)
        rev = self.forward(a)
        inv = np.linalg.norm(x - rev, axis=1).max(initial=0.0)
        return dict(
            min_jac=float(jac.min()),
            max_jac=float(jac.max()),
            folds=int(np.sum(ratio <= 0)),
            strain_max=strain,
            affine_det=linear_det,
            affine_min_stretch=float(affine_scale.min()),
            affine_max_stretch=float(affine_scale.max()),
            max_roundtrip_um=float(inv),
            p95_local_um=float(np.percentile(np.linalg.norm(self.residual(x), axis=1), 95)),
            max_local_um=float(disp.max()),
        )

    def save(self, path):
        data = dict(affine=self.M, inv_affine=self.inv)
        if self.field is not None:
            data.update(displacement=self.field, origin=self.lattice.origin, pitch=self.lattice.pitch)
        np.savez_compressed(path, **data)

    @staticmethod
    def load(path):
        with np.load(path, allow_pickle=False) as t:
            if "displacement" in t:
                field = t["displacement"]
                return Warp(t["affine"], Grid(field.shape[:2], float(t["pitch"]), *t["origin"]), field)
            return Warp(t["affine"])


def regular(diag, config):
    return (
        diag["folds"] == 0
        and diag["strain_max"] <= config["max_strain"]
        and diag["min_jac"] >= config["min_jacobian"]
        and diag["max_jac"] <= config["max_jacobian"]
        and diag["affine_min_stretch"] >= 0.9
        and diag["affine_max_stretch"] <= 1.1
        and diag["max_roundtrip_um"] <= config["max_inverse_error_um"]
    )
