import argparse
import json
import math
import os
import sys

import numpy as np
import pandas as pd

from calib import (add_columns, calibration_table, calibration_error,
                   white_near_zero, large_gap_favorite)

TRAIN_FILE = os.path.join("data", "lichess_db_standard_rated_2015-04.csv.gz")
RES = "results"
DEFAULT_OUT = os.path.join("app", "chess_summary.json")

EXTRACT = dict(games_read=1_785_418, dropped_abandoned=11_881, kept=1_773_537)


def clean(x):
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        x = float(x)
        return None if (math.isnan(x) or math.isinf(x)) else round(x, 6)
    return x


def predict(d, c=0.0, s=1.0):
    return 1.0 / (1.0 + 10.0 ** (-(d + c) / (400.0 * s)))


def cal_records(d, model_params):
    base = None
    for name in ("M1", "M2", "M3"):
        p = model_params[name]["params"]
        x = d.copy()
        x["expected"] = predict(x["diff"].to_numpy(float), p["c"], p["s"])
        t = calibration_table(x)
        if base is None:
            base = t[["bin_start", "games", "observed", "se"]].copy()
        base[f"expected_{name}"] = t["expected"].to_numpy()
    return base.to_dict("records")


def verdict_t1(w0):
    lo, hi = w0["mean"] - 1.96 * w0["se"], w0["mean"] + 1.96 * w0["se"]
    if lo >= 0.52 and hi <= 0.55:
        return "held"
    if hi < 0.52 or lo > 0.55:
        return "missed"
    return "inconclusive"


def verdict_t2(lg):
    hi = lg["gap"] + 1.96 * lg["se"]
    if hi < -0.02:
        return "held"
    if lg["gap"] > -0.02:
        return "missed"
    return "inconclusive"


def load_json(path):
    if not os.path.exists(path):
        sys.exit(f"Dosya yok: {path} ")
    with open(path) as f:
        return json.load(f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--path", default=TRAIN_FILE)
    ap.add_argument("--out", default=DEFAULT_OUT)
    a = ap.parse_args()
    if "2015-05" in a.path:
        sys.exit("DUR: 2015-05 kilitli test ayi. Bu script sadece egitim ayini okur.")
    if not os.path.exists(a.path):
        sys.exit(f"Dosya yok: {a.path}")

    models = load_json(os.path.join(RES, "03_models.json"))
    sim_all = load_json(os.path.join(RES, "04_noise_sim_all.json"))
    sim_no = load_json(os.path.join(RES, "04_noise_sim_no1500.json"))
    for sim in (sim_all, sim_no):
        if "curves" not in sim:
            sys.exit("04 ciktisinda egri noktalari yok.")

    df = add_columns(pd.read_csv(a.path))
    n = len(df)
    if n != EXTRACT["kept"]:
        print(f"UYARI: CSV'de {n:,} satir var, extract ciktisinda {EXTRACT['kept']:,} idi. ")

    win, draw, loss = (df["result"] == 1).mean(), (df["result"] == 0).mean(), (df["result"] == -1).mean()
    by_speed = {}
    for sp, d in df.groupby("speed"):
        by_speed[sp] = dict(games=len(d), draw_rate=(d["result"] == 0).mean(),
                            mean_rating=pd.concat([d.white_elo, d.black_elo]).mean(),
                            white_score_overall=d["score"].mean())
    min_elo = df[["white_elo", "black_elo"]].min(axis=1)
    tail = {f"both_ge_{t}": int((min_elo >= t).sum()) for t in (1800, 2000, 2200, 2400)}
    overall = dict(games=n, white_win=win, draw=draw, black_win=loss,
                   white_score=df["score"].mean(), by_speed=by_speed, both_players_at_least=tail)

    allr = pd.concat([df.white_elo, df.black_elo])
    edges = np.arange(600, 2900, 50)
    cnt, _ = np.histogram(allr.clip(600, 2849), bins=edges)
    ratings_hist = dict(bin_start=[int(e) for e in edges[:-1]], count=[int(c) for c in cnt])

    m1500 = (df["white_elo"] == 1500) | (df["black_elo"] == 1500)
    calib = dict(all=cal_records(df, models["all"]),
                 no1500=cal_records(df[~m1500], models["no1500"]),
                 by_speed={sp: cal_records(d, models["all"]) for sp, d in df.groupby("speed")})

    ad = df["diff"].abs()
    dedges = [0, 50, 100, 150, 200, 300, 400, 600, 10_000]
    labels = dedges[:-1]
    cats = pd.cut(ad, dedges, right=False, labels=labels)
    g = df.groupby(cats, observed=True)["result"].agg(games="size", draw_rate=lambda s: (s == 0).mean())
    draws = dict(abs_diff_bin_start=[int(i) for i in g.index], games=[int(v) for v in g["games"]],
                 draw_rate=[float(v) for v in g["draw_rate"]],
                 note="bin i = [abs_diff_bin_start[i], abs_diff_bin_start[i+1])")

    w0 = white_near_zero(df)
    lg = large_gap_favorite(df)
    ce = calibration_error(calibration_table(df))
    test = None
    tpath = os.path.join(RES, "06_test.json")
    if os.path.exists(tpath):
        test = load_json(tpath)
    predictions = dict(
        t1=dict(white_score=w0["mean"], ci95=[w0["mean"] - 1.96 * w0["se"], w0["mean"] + 1.96 * w0["se"]],
                n=w0["n"], predicted_range=[0.52, 0.55], verdict=verdict_t1(w0)),
        t2=dict(favorite_gap=lg["gap"], ci95=[lg["gap"] - 1.96 * lg["se"], lg["gap"] + 1.96 * lg["se"]],
                observed=lg["observed"], expected=lg["expected"], n=lg["n"],
                predicted_gap_below=-0.02, verdict=verdict_t2(lg)),
        t3=dict(games_both_ge_2400=tail["both_ge_2400"], predicted_below=2000,
                verdict="held" if tail["both_ge_2400"] < 2000 else "missed"),
        t4=dict(draw_rate=draw, predicted_below=0.05, verdict="held" if draw < 0.05 else "missed"),
        t5=dict(train_calibration_error=ce, verdict="pending" if test is None else "see_test"),
        status_note="T2 and T5 written before any results; T1, T3, T4 finalized after seeing "
                    "game counts and outcome totals (not calibration results).")

    out = dict(
        meta=dict(
            source="Lichess open database (CC0), standard rated games, https://database.lichess.org/",
            train_month="2015-04", test_month="2015-05",
            extraction=EXTRACT,
            filters="standard variant; result 1-0, 0-1 or 1/2-1/2; both ratings numeric; "
                    "terminations Abandoned and Rules infraction removed",
            bins=dict(width=50, range=[-600, 600], min_games=200),
            formulas=dict(
                M1="E = 1/(1+10^(-d/400))",
                M2="E = 1/(1+10^(-(d+c)/400))",
                M3="E = 1/(1+10^(-(d+c)/(400*s)))",
                d="white rating minus black rating; E = expected score (win=1, draw=0.5)")),
        overall=overall,
        ratings_hist=ratings_hist,
        calibration=calib,
        models=models,
        draws=draws,
        predictions=predictions,
        noise_sim=dict(all=sim_all, no1500=sim_no),
        test=test,
    )

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(clean(out), f, separators=(",", ":"), allow_nan=False)
    size = os.path.getsize(a.out)
    print(f"Yazildi: {a.out} ")
    print("Test ayi sonucu:", "dahil" if test is not None else "yok")
    print("T1:", predictions["t1"]["verdict"], "| T2:", predictions["t2"]["verdict"],
          "| T3:", predictions["t3"]["verdict"], "| T4:", predictions["t4"]["verdict"])


if __name__ == "__main__":
    main()