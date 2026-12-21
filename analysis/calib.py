
import numpy as np
import pandas as pd

BIN_WIDTH = 50
BIN_RANGE = (-600, 600)
MIN_GAMES = 200


def add_columns(df):
    df = df.copy()
    df["diff"] = df["white_elo"] - df["black_elo"]
    df["score"] = (df["result"] + 1) / 2
    df["expected"] = 1 / (1 + 10 ** (-df["diff"] / 400))
    return df


def calibration_table(df):
    lo, hi = BIN_RANGE
    edges = np.arange(lo, hi + BIN_WIDTH, BIN_WIDTH)
    d = df[(df["diff"] >= lo) & (df["diff"] < hi)]
    b = pd.cut(d["diff"], edges, right=False)
    g = d.groupby(b, observed=True).agg(
        games=("score", "size"),
        observed=("score", "mean"),
        expected=("expected", "mean"),
        sd=("score", "std"),
    )
    g["bin_start"] = [int(i.left) for i in g.index]
    g = g.reset_index(drop=True)
    g["gap"] = g["observed"] - g["expected"]
    g["se"] = g["sd"] / np.sqrt(g["games"])
    return g[g["games"] >= MIN_GAMES].reset_index(drop=True)


def calibration_error(table):
    if len(table) == 0:
        return float("nan")
    return float(np.average(table["gap"].abs(), weights=table["games"]))


def white_near_zero(df):
    d = df[df["diff"].abs() < 25]
    n = len(d)
    if n < 2:
        return dict(n=n, mean=float("nan"), se=float("nan"))
    return dict(n=n, mean=float(d["score"].mean()), se=float(d["score"].std() / np.sqrt(n)))


def large_gap_favorite(df):
    d = df[df["diff"].abs() >= 200].copy()
    fav_white = d["diff"] > 0
    d["obs_fav"] = np.where(fav_white, d["score"], 1 - d["score"])
    d["exp_fav"] = np.where(fav_white, d["expected"], 1 - d["expected"])
    d["gap"] = d["obs_fav"] - d["exp_fav"]
    out = dict(n=len(d))
    if len(d) < 2:
        return out
    out.update(gap=float(d["gap"].mean()), se=float(d["gap"].std() / np.sqrt(len(d))),
               observed=float(d["obs_fav"].mean()), expected=float(d["exp_fav"].mean()))
    for name, mask in (("favori_beyaz", fav_white), ("favori_siyah", ~fav_white)):
        s = d[mask]
        out[name] = dict(n=len(s), gap=float(s["gap"].mean()) if len(s) else float("nan"))
    return out