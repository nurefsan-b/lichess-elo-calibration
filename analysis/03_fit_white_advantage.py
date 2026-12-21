
import argparse
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize

from calib import (add_columns, calibration_table, calibration_error,
                   white_near_zero, large_gap_favorite)

TRAIN_FILE = os.path.join("data", "lichess_db_standard_rated_2015-04.csv.gz")
OUT_DIR = "results"
EPS = 1e-12


def predict(d, c=0.0, s=1.0):
    return 1.0 / (1.0 + 10.0 ** (-(d + c) / (400.0 * s)))


def neg_loglik(params, d, y, w, free):
    c = params[0] if "c" in free else 0.0
    s = np.exp(params[1]) if "s" in free else 1.0   
    p = np.clip(predict(d, c, s), EPS, 1 - EPS)
    return -np.sum(w * (y * np.log(p) + (1 - y) * np.log(1 - p))) / np.sum(w)


def cells(df):
    g = df.groupby(["diff", "score"]).size().reset_index(name="w")
    return g["diff"].to_numpy(float), g["score"].to_numpy(float), g["w"].to_numpy(float)


def fit(d, y, w, free):
    if not free:
        return dict(c=0.0, s=1.0)
    x0 = [0.0] + ([0.0] if "s" in free else [])
    r = minimize(neg_loglik, x0, args=(d, y, w, free), method="Nelder-Mead",
                 options=dict(xatol=1e-3, fatol=1e-10, maxiter=500))
    return dict(c=float(r.x[0]) if "c" in free else 0.0,
                s=float(np.exp(r.x[1])) if "s" in free else 1.0)


MODELS = {"M1": (), "M2": ("c",), "M3": ("c", "s")}


def evaluate(df, params):
    d = df.copy()
    d["expected"] = predict(d["diff"].to_numpy(float), params["c"], params["s"])
    tab = calibration_table(d)
    p = np.clip(d["expected"].to_numpy(), EPS, 1 - EPS)
    y = d["score"].to_numpy()
    ll = float(np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))
    lg = large_gap_favorite(d)
    return dict(calibration_error_pp=100 * calibration_error(tab),
                mean_loglik=ll, favorite_gap_pp=100 * lg.get("gap", float("nan"))), tab


def run(df, label, boot, rng):
    d, y, w = cells(df)
    N = int(w.sum())
    out, tabs = {}, {}
    print(f"\n=== {label} ({len(df):,} oyun) ===")
    for name, free in MODELS.items():
        p = fit(d, y, w, free)
        ev, tab = evaluate(df, p)
        out[name] = dict(params=p, **ev)
        tabs[name] = tab
        if boot and free:
            draws = []
            for _ in range(boot):
                wb = rng.multinomial(N, w / N).astype(float)  
                draws.append(fit(d, y, wb, free))
            for k in ("c", "s"):
                if (k == "c" and "c" in free) or (k == "s" and "s" in free):
                    v = np.array([q[k] for q in draws])
                    out[name][f"{k}_ci95"] = [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
        ps = f"c={p['c']:+.2f}" if "c" in free else "c=0"
        ps += f", s={p['s']:.3f}" if "s" in free else ", s=1"
        ci = ""
        for k in ("c", "s"):
            if f"{k}_ci95" in out[name]:
                lo, hi = out[name][f"{k}_ci95"]
                ci += f"  {k} %95 GA [{lo:.3f}, {hi:.3f}]"
        print(f"{name}: {ps}{ci}")
        print(f"     kalibrasyon hatasi {ev['calibration_error_pp']:.2f} puan | "
              f"ort. log-olabilirlik {ev['mean_loglik']:.5f} | "
              f"|fark|>=200 favori sapmasi {ev['favorite_gap_pp']:+.2f} puan")
    return out, tabs


def plot(tabs, path):
    fig, ax = plt.subplots(figsize=(7.5, 5))
    ax.axhline(0, color="k", lw=1)
    style = {"M1": ("o-", "#4c72b0"), "M2": ("s-", "#dd8452"), "M3": ("^-", "#55a868")}
    for name, tab in tabs.items():
        fmt, col = style[name]
        ax.plot(tab["bin_start"] + 25, 100 * tab["gap"], fmt, ms=4, color=col, label=name)
    ax.set(title="Sapma (gozlenen - model beklentisi), egitim ayi 2015-04",
           xlabel="Reyting farki (beyaz - siyah), kutu ortasi", ylabel="Yuzde puan")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=130)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--path", default=TRAIN_FILE)
    ap.add_argument("--boot", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if "2015-05" in a.path:
        sys.exit("DUR: 2015-05 kilitli test ayi. Bu script sadece egitim ayini okur.")
    if not os.path.exists(a.path):
        sys.exit(f"Dosya yok: {a.path}")
    os.makedirs(OUT_DIR, exist_ok=True)
    rng = np.random.default_rng(a.seed)

    df = add_columns(pd.read_csv(a.path))
    res_all, tabs_all = run(df, "A) tum oyunlar", a.boot, rng)
    m1500 = (df["white_elo"] == 1500) | (df["black_elo"] == 1500)
    res_no, _ = run(df[~m1500], "B) 1500'ler cikarilmis (duyarlilik)", a.boot, rng)

    with open(os.path.join(OUT_DIR, "03_models.json"), "w") as f:
        json.dump(dict(all=res_all, no1500=res_no), f, indent=2)
    plot(tabs_all, os.path.join(OUT_DIR, "03_models_gap.png"))
    print(f"\nYazildi: {OUT_DIR}/03_models.json, 03_models_gap.png")


if __name__ == "__main__":
    main()