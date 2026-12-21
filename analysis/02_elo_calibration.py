
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from calib import (add_columns, calibration_table, calibration_error,
                   white_near_zero, large_gap_favorite)

TRAIN_FILE = os.path.join("data", "lichess_db_standard_rated_2015-04.csv.gz")
OUT_DIR = "results"


def pp(x):
    return 100 * x


def analyze(df, label, save_table=None, verbose=True):
    tab = calibration_table(df)
    ce = calibration_error(tab)
    w0 = white_near_zero(df)
    lg = large_gap_favorite(df)
    res = dict(label=label, games=len(df), bins_kept=len(tab),
               calibration_error_pp=pp(ce), white_near_zero=w0, large_gap=lg)
    if save_table:
        tab.to_csv(save_table, index=False)
    if verbose:
        print(f"\n=== {label} ({len(df):,} oyun) ===")
        print(f"Kullanilan kutu: {len(tab)}")
        print(f"Kalibrasyon hatasi: {pp(ce):.2f} yuzde puan")
        if w0["n"] > 1:
            lo, hi = w0["mean"] - 1.96 * w0["se"], w0["mean"] + 1.96 * w0["se"]
            print(f"[T1] |fark|<25: beyaz skoru %{pp(w0['mean']):.2f} "
                  f"(%95 GA: %{pp(lo):.2f} - %{pp(hi):.2f}, n={w0['n']:,})")
        if "gap" in lg:
            lo, hi = lg["gap"] - 1.96 * lg["se"], lg["gap"] + 1.96 * lg["se"]
            print(f"[T2] |fark|>=200: favorinin gozlenen skoru %{pp(lg['observed']):.2f}, "
                  f"Elo beklentisi %{pp(lg['expected']):.2f}")
            print(f"     fark (gozlenen - beklenen): {pp(lg['gap']):+.2f} puan "
                  f"(%95 GA: {pp(lo):+.2f} ile {pp(hi):+.2f}, n={lg['n']:,})")
            for k in ("favori_beyaz", "favori_siyah"):
                print(f"       {k}: {pp(lg[k]['gap']):+.2f} puan (n={lg[k]['n']:,})")
    return res, tab


def plot(tab_all, tab_no1500, path):
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    x = tab_all["expected"]
    ax[0].plot([0, 1], [0, 1], "k--", lw=1, label="Mukemmel kalibrasyon")
    ax[0].errorbar(x, tab_all["observed"], yerr=1.96 * tab_all["se"], fmt="o", ms=4,
                   color="#4c72b0", label="Gozlenen (tum oyunlar, %95 GA)")
    ax[0].set(title="Elo beklentisi vs gozlenen beyaz skoru (2015-04)",
              xlabel="Elo beklentisi", ylabel="Gozlenen skor")
    ax[0].legend(loc="upper left")

    ax[1].axhline(0, color="k", lw=1)
    ax[1].errorbar(tab_all["bin_start"] + 25, 100 * tab_all["gap"], yerr=100 * 1.96 * tab_all["se"],
                   fmt="o-", ms=4, color="#4c72b0", label="Tum oyunlar")
    ax[1].errorbar(tab_no1500["bin_start"] + 28, 100 * tab_no1500["gap"],
                   yerr=100 * 1.96 * tab_no1500["se"], fmt="s--", ms=4, color="#dd8452",
                   label="1500'ler cikarilmis")
    ax[1].set(title="Sapma: gozlenen - beklenen (yuzde puan)",
              xlabel="Reyting farkı (beyaz - siyah), kutu ortasi", ylabel="Yuzde puan")
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=130)


def main(path=TRAIN_FILE):
    if "2015-05" in path:
        sys.exit("DUR: 2015-05 kilitli test ayi. Bu script sadece egitim ayini okur.")
    if not os.path.exists(path):
        sys.exit(f"Dosya yok: {path}")
    os.makedirs(OUT_DIR, exist_ok=True)

    df = add_columns(pd.read_csv(path))

    res_all, tab_all = analyze(df, "A) ANA SONUC: tum oyunlar",
                               save_table=os.path.join(OUT_DIR, "02_calibration_bins_all.csv"))

    mask1500 = (df["white_elo"] == 1500) | (df["black_elo"] == 1500)
    print(f"\nTam 1500 iceren oyun: {mask1500.sum():,} ({mask1500.mean():.2%})")
    res_no, tab_no = analyze(df[~mask1500], "B) DUYARLILIK: 1500'ler cikarilmis",
                             save_table=os.path.join(OUT_DIR, "02_calibration_bins_no1500.csv"))

    print("\n=== C) IKINCIL: hiz kategorisine gore ===")
    by_speed = {}
    for sp, d in df.groupby("speed"):
        r, _ = analyze(d, f"hiz = {sp}", verbose=False)
        by_speed[sp] = r
        ce = r["calibration_error_pp"]
        w0 = r["white_near_zero"]
        lg = r["large_gap"]
        w0s = f"%{pp(w0['mean']):.2f}" if w0["n"] > 1 else "n/a"
        lgs = f"{pp(lg['gap']):+.2f}" if "gap" in lg else "n/a"
        print(f"  {sp:15s} oyun={len(d):>9,}  kutu={r['bins_kept']:>2}  "
              f"kal.hata={ce:5.2f}  T1 beyaz skoru={w0s:>8}  T2 sapma={lgs:>7} puan")

    summary = dict(all=res_all, no1500=res_no, by_speed=by_speed)
    with open(os.path.join(OUT_DIR, "02_summary.json"), "w") as f:
        json.dump(summary, f, indent=2, default=float)

    plot(tab_all, tab_no, os.path.join(OUT_DIR, "02_calibration.png"))
    print(f"\nYazildi: {OUT_DIR}/02_calibration.png, 02_summary.json, 02_calibration_bins_*.csv")


if __name__ == "__main__":
    main(*sys.argv[1:2])