"""B0 : prétraitement photométrique par image, sans image cible.

Méthode fixée dans docs/hypotheses.md (2026-11-22) : balance des blancs « monde gris », puis CLAHE
sur le canal L de Lab (tuiles 8 × 8, écrêtage 2,0 au sens d'OpenCV), retour en RVB. Le CLAHE suit
l'algorithme 8 bits d'OpenCV (écrêtage, redistribution du surplus, interpolation bilinéaire des
tables entre centres de tuiles) ; il est écrit en torch pour ne dépendre ni d'OpenCV ni de
scikit-image.
"""
from __future__ import annotations

from collections.abc import Callable

import torch
import torch.nn.functional as F

PREPROCESSES = ("none", "grayworld_clahe")

# sRGB D65, mêmes constantes qu'OpenCV.
_M = torch.tensor([[0.412453, 0.357580, 0.180423],
                   [0.212671, 0.715160, 0.072169],
                   [0.019334, 0.119193, 0.950227]], dtype=torch.float64)
_WH = (0.950456, 1.0, 1.088754)
_T = 0.008856
_K = 903.3


def gray_world(image: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """[3, H, W] dans [0, 1] : chaque canal multiplié pour que sa moyenne égale celle des trois canaux."""
    m = image.mean(dim=(1, 2))
    g = torch.where(m > eps, m.mean() / m.clamp(min=eps), torch.ones_like(m))
    return (image * g.view(3, 1, 1)).clamp(0, 1)


def _lin(c: torch.Tensor) -> torch.Tensor:
    return torch.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _gam(c: torch.Tensor) -> torch.Tensor:
    return torch.where(c <= 0.0031308, 12.92 * c, 1.055 * c.clamp(min=0) ** (1 / 2.4) - 0.055)


def rgb_to_lab(image: torch.Tensor) -> torch.Tensor:
    """[3, H, W] sRGB dans [0, 1] -> Lab, L dans [0, 100]."""
    x = image.to(torch.float64)
    xyz = torch.einsum("ij,jhw->ihw", _M, _lin(x))
    xyz = xyz / torch.tensor(_WH, dtype=torch.float64).view(3, 1, 1)
    f = torch.where(xyz > _T, xyz.clamp(min=0) ** (1 / 3), 7.787 * xyz + 16 / 116)
    y = xyz[1]
    L = torch.where(y > _T, 116 * y.clamp(min=0) ** (1 / 3) - 16, _K * y)
    return torch.stack([L, 500 * (f[0] - f[1]), 200 * (f[1] - f[2])]).to(image.dtype)


def lab_to_rgb(lab: torch.Tensor) -> torch.Tensor:
    """Inverse exact de `rgb_to_lab`, résultat borné à [0, 1]."""
    L, a, b = lab.to(torch.float64)
    fy = (L + 16) / 116
    fx, fz = fy + a / 500, fy - b / 200
    inv = lambda t: torch.where(t ** 3 > _T, t ** 3, (t - 16 / 116) / 7.787)  # noqa: E731
    y = torch.where(L > _K * _T, fy ** 3, L / _K)
    xyz = torch.stack([inv(fx), y, inv(fz)]) * torch.tensor(_WH, dtype=torch.float64).view(3, 1, 1)
    rgb = torch.einsum("ij,jhw->ihw", torch.linalg.inv(_M), xyz)
    return _gam(rgb).clamp(0, 1).to(lab.dtype)


def clahe(values: torch.Tensor, clip_limit: float = 2.0, tiles: tuple[int, int] = (8, 8)) -> torch.Tensor:
    """CLAHE d'OpenCV sur une image 8 bits [H, W] (entiers 0 à 255) ; renvoie des entiers 0 à 255."""
    H, W = values.shape
    ny, nx = tiles
    v = values.to(torch.long).clamp(0, 255)
    py, px = (-H) % ny, (-W) % nx
    vp = v
    if py or px:
        vp = F.pad(v[None, None].float(), (0, px, 0, py), mode="reflect")[0, 0].long()
    th, tw = vp.shape[0] // ny, vp.shape[1] // nx
    ar = th * tw
    tl = vp.reshape(ny, th, nx, tw).permute(0, 2, 1, 3).reshape(ny * nx, ar)
    hs = torch.zeros(ny * nx, 256, dtype=torch.long).scatter_add_(1, tl, torch.ones_like(tl))
    cl = max(int(clip_limit * ar / 256), 1) if clip_limit > 0 else 0
    if cl:
        ex = (hs - cl).clamp(min=0).sum(1)
        hs = hs.clamp(max=cl)
        rb = ex // 256
        hs += rb[:, None]
        rs = ex - rb * 256
        st = torch.where(rs > 0, (256 // rs.clamp(min=1)).clamp(min=1), torch.ones_like(rs))
        k = torch.arange(256)
        ix = k[None] * st[:, None]
        ok = (k[None] < rs[:, None]) & (ix < 256)
        hs.scatter_add_(1, ix.clamp(max=255), ok.long())
    lut = torch.round(hs.cumsum(1).double() * (255.0 / ar)).clamp(0, 255).reshape(ny, nx, 256)

    def pos(n: int, sz: int, cnt: int):
        f = torch.arange(n, dtype=torch.float64) * (1.0 / sz) - 0.5  # comme OpenCV : y * inv_th - 0,5
        a = torch.floor(f)
        w = f - a
        a = a.long()
        return a.clamp(min=0), (a + 1).clamp(max=cnt - 1), w

    y1, y2, wy = pos(H, th, ny)
    x1, x2, wx = pos(W, tw, nx)
    g = lambda yy, xx: lut[yy[:, None], xx[None, :], v]  # noqa: E731
    wy, wx = wy[:, None], wx[None, :]
    r = (g(y1, x1) * (1 - wx) + g(y1, x2) * wx) * (1 - wy) + (g(y2, x1) * (1 - wx) + g(y2, x2) * wx) * wy
    return torch.round(r).clamp(0, 255).to(torch.long)


def grayworld_clahe(image: torch.Tensor) -> torch.Tensor:
    """B0 : [3, H, W] dans [0, 1] -> [3, H, W] dans [0, 1]."""
    lab = rgb_to_lab(gray_world(image))
    l8 = torch.round(lab[0] * 255 / 100).clamp(0, 255)
    lab = torch.stack([clahe(l8).to(lab.dtype) * 100 / 255, lab[1], lab[2]])
    return lab_to_rgb(lab)


def get_preprocess(name: str) -> Callable[[torch.Tensor], torch.Tensor] | None:
    """None pour « none », sinon la transformation par image correspondante."""
    if name == "none":
        return None
    if name == "grayworld_clahe":
        return grayworld_clahe
    raise ValueError(f"Prétraitement inconnu : {name!r} (attendu : {', '.join(PREPROCESSES)})")
