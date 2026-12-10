"""Basic infrared-visible fusion metrics: EN, SD, SF, MI, Qabf, Qcc.

Usage:
    python eval_metrics.py --fused results/xxx --vis path/to/Visible --ir path/to/Infrared
"""
import argparse
import os

import numpy as np
from PIL import Image
from scipy.ndimage import sobel

GAMMA_G, KAPPA_G, SIGMA_G = 0.9994, -15.0, 0.5
GAMMA_A, KAPPA_A, SIGMA_A = 0.9879, -22.0, 0.8
EPS = 1e-12


def load_gray(path):
    return np.asarray(Image.open(path).convert("L"), dtype=np.float64) / 255.0


def entropy(x):
    hist = np.histogram(x, bins=256, range=(0, 1))[0].astype(np.float64)
    p = hist / hist.sum()
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def std(x):
    return float(x.std())


def spatial_freq(x):
    rf = np.sqrt(((x[:, 1:] - x[:, :-1]) ** 2).mean())
    cf = np.sqrt(((x[1:, :] - x[:-1, :]) ** 2).mean())
    return float(np.sqrt(rf ** 2 + cf ** 2))


def mutual_info(a, b):
    ha = np.histogram(a, bins=256, range=(0, 1))[0].astype(np.float64)
    hb = np.histogram(b, bins=256, range=(0, 1))[0].astype(np.float64)
    joint = np.histogram2d(a.ravel(), b.ravel(), bins=256, range=[[0, 1], [0, 1]])[0]
    n = joint.sum()
    pj = joint / n
    pa = (ha / ha.sum())[:, None]
    pb = (hb / hb.sum())[None, :]
    mask = pj > 0
    return float((pj[mask] * np.log2(pj[mask] / (pa @ pb)[mask])).sum())


def edge_strength_orientation(x):
    gx = sobel(x, axis=1)
    gy = sobel(x, axis=0)
    g = np.hypot(gx, gy)
    alpha = np.arctan2(gy, gx)
    return g, alpha


def _preserve(v):
    return GAMMA_G / (1.0 + np.exp(KAPPA_G * (v - SIGMA_G)))


def qabf(f, a, b):
    ga, aa = edge_strength_orientation(a)
    gb, ab = edge_strength_orientation(b)
    gf, af = edge_strength_orientation(f)

    def q_ag(gx):
        rel = np.where(gf > gx, gx / (gf + EPS), gf / (gx + EPS))
        return _preserve(rel)

    def q_aa(ax):
        rel = 1.0 - np.abs(ax - af) / (np.pi / 2)
        return GAMMA_A / (1.0 + np.exp(KAPPA_A * (rel - SIGMA_A)))

    qa = q_ag(ga) * q_aa(aa)
    qb = q_ag(gb) * q_aa(ab)
    num = (qa * ga + qb * gb).sum()
    den = (ga + gb).sum()
    return float(num / (den + EPS))


def qcc(f, a, b):
    def corr(x, y):
        x = x.ravel() - x.mean()
        y = y.ravel() - y.mean()
        return float((x * y).sum() / (np.sqrt((x * x).sum() * (y * y).sum()) + EPS))

    return 0.5 * (corr(f, a) + corr(f, b))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fused", required=True)
    ap.add_argument("--vis", required=True)
    ap.add_argument("--ir", required=True)
    args = ap.parse_args()

    keys = ("EN", "SD", "SF", "MI", "Qabf", "Qcc")
    acc = {k: [] for k in keys}
    names = sorted(f for f in os.listdir(args.fused) if f.lower().endswith(".png"))
    if not names:
        raise SystemExit(f"no png in {args.fused}")

    for name in names:
        f = load_gray(os.path.join(args.fused, name))
        a = load_gray(os.path.join(args.vis, name))
        b = load_gray(os.path.join(args.ir, name))
        if f.shape != a.shape:
            f = np.asarray(Image.fromarray((f * 255).astype(np.uint8)).resize((a.shape[1], a.shape[0])),
                           dtype=np.float64) / 255.0
        acc["EN"].append(entropy(f))
        acc["SD"].append(std(f))
        acc["SF"].append(spatial_freq(f))
        acc["MI"].append(mutual_info(f, a) + mutual_info(f, b))
        acc["Qabf"].append(qabf(f, a, b))
        acc["Qcc"].append(qcc(f, a, b))

    print(f"images: {len(names)}")
    for k in keys:
        print(f"{k:>5}: {np.mean(acc[k]):.4f}")


if __name__ == "__main__":
    main()
