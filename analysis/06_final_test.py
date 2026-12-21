
import argparse
import json
import math
import os
import sys

import numpy as np
import pandas as pd

from calib import (add_columns, calibration_table, calibration_error,
                   white_near_zero, large_gap_favorite)

TEST_FILE = os.path.join("data", "lichess_db_standard_rated_2015-05.csv.gz")
RES = "results"
OUT = os.path.join(RES, "06_test.json")
EPS = 1e-12


def predict(d, c=0.0, s=1.0):
    return 1.0 / (1.0 + 10.0 ** (-(d + c) / (400.0 * s)))


def eval_model(df, params):
    d = df.copy()
    d["expected"] = predict(d["diff"].to_numpy(float), params["c"], params["s"])
    tab = calibration_table(d)
    p = np.clip(d["expected"].to_numpy(), EPS, 1 - EPS)
    y = d["score"].to_numpy()
    ll = float(np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))
    lg = large_gap_favorite(d)
    return dict(calibration_error_pp=100 * calibration_error(tab), mean_loglik=ll,
                favorite_gap_pp=100 * lg["gap"]), tab


def block(df, train_models):
    out, tabs = {}, {}
    for name in ("M1", "M2", "M3"):
        ev, tab = eval_model(df, train_models[name]["params"])
        tr = train_models[name]["calibration_error_pp"]
        ev.update(params=train_models[name]["params"], train_calibration_error_pp=tr,
                  train_mean_loglik=train_models[name]["mean_loglik"],
                  calibration_error_diff_pp=ev["calibration_error_pp"] - tr)
        out[name], tabs[name] = ev, tab
    return out, tabs


def clean(x):
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, (float, np.floating)):
        x = float(x)
        return None if (math.isnan(x) or math.isinf(x)) else round(x, 6)
    return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--path", default=TEST_FILE)
    ap.add_argument("--yes", action="store_true")
    ap.add_argument("--rerun", action="store_true")
    a = ap.parse_args()

    if os.path.exists(OUT) and not a.rerun:
        sys.exit(f"DUR: {OUT} zaten var")
    if not os.path.exists(a.path):
        sys.exit(f"Dosya yok: {a.path}")
    models_path = os.path.join(RES, "03_models.json")
    if not os.path.exists(models_path):
        sys.exit(f"Dosya yok: {models_path}")
    train = json.load(open(models_path))

    if not a.yes:
        print("Kilitli test ayi acilacak:")
        print("sonuc ne cikarsa ciksin model degistirilmeyecek.")
        if input("Devam etmek icin 'evet' yaz: ").strip().lower() != "evet":
            sys.exit("Iptal edildi.")

    df = add_columns(pd.read_csv(a.path))
    n = len(df)
    print(f"\nTest ayi: {n:,} oyun")

    res_all, tabs = block(df, train["all"])
    m1500 = (df["white_elo"] == 1500) | (df["black_elo"] == 1500)
    res_no, _ = block(df[~m1500], train["no1500"])
    t5_diff = abs(res_all["M1"]["calibration_error_diff_pp"])
    t5 = dict(train_calibration_error_pp=res_all["M1"]["train_calibration_error_pp"],
              test_calibration_error_pp=res_all["M1"]["calibration_error_pp"],
              abs_diff_pp=t5_diff, threshold_pp=1.0, verdict="held" if t5_diff <= 1.0 else "missed")
    w0 = white_near_zero(df)
    lg = large_gap_favorite(df)
    min_elo = df[["white_elo", "black_elo"]].min(axis=1)
    draw = float((df["result"] == 0).mean())
    t1 = dict(white_score=w0["mean"], ci95=[w0["mean"] - 1.96 * w0["se"], w0["mean"] + 1.96 * w0["se"]], n=w0["n"])
    t2 = dict(favorite_gap=lg["gap"], ci95=[lg["gap"] - 1.96 * lg["se"], lg["gap"] + 1.96 * lg["se"]], n=lg["n"])
    t3 = dict(games_both_ge_2400=int((min_elo >= 2400).sum()))
    t4 = dict(draw_rate=draw)

    cal = tabs["M1"][["bin_start", "games", "observed", "se"]].copy()
    for name in ("M1", "M2", "M3"):
        cal[f"expected_{name}"] = tabs[name]["expected"].to_numpy()
    cal_records = [dict(r._asdict()) for r in cal.drop(columns=[]).itertuples(index=False)]

    out = dict(test_month="2015-05", games=n, params_fixed_from_train=True,
               models=res_all, no1500=res_no, t1=t1, t2=t2, t3=t3, t4=t4, t5=t5,
               calibration=cal_records)
    os.makedirs(RES, exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(clean(out), f, indent=2, allow_nan=False)

    print("\n=== Model | kalibrasyon hatasi (puan): Nisan -> Mayis | log-olabilirlik: Nisan -> Mayis ===")
    for name in ("M1", "M2", "M3"):
        r = res_all[name]
        print(f"{name}: {r['train_calibration_error_pp']:.2f} -> {r['calibration_error_pp']:.2f}   "
              f"({r['calibration_error_diff_pp']:+.2f})   |   "
              f"{r['train_mean_loglik']:.5f} -> {r['mean_loglik']:.5f}   | favori sapmasi {r['favorite_gap_pp']:+.2f}")
    print("\n1500'suz (ikincil):")
    for name in ("M1", "M2", "M3"):
        r = res_no[name]
        print(f"  {name}: {r['train_calibration_error_pp']:.2f} -> {r['calibration_error_pp']:.2f}")
    print(f"\n[T5] M1 kalibrasyon hatasi farki: {t5_diff:.2f} puan (esik 1.00) -> {t5['verdict'].upper()}")
    print(f"[T1] |fark|<25 beyaz skoru: %{100*t1['white_score']:.2f} (%95 GA %{100*t1['ci95'][0]:.2f} - %{100*t1['ci95'][1]:.2f}, n={t1['n']:,})")
    print(f"[T2] favori sapmasi: {100*t2['favorite_gap']:+.2f} puan (n={t2['n']:,})")
    print(f"[T3] iki oyuncu da >=2400: {t3['games_both_ge_2400']:,} | [T4] beraberlik: %{100*draw:.2f}")
    print(f"\nYazildi: {OUT}")


if __name__ == "__main__":
    main()