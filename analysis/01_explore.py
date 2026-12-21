import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

TRAIN_FILE = os.path.join("data", "lichess_db_standard_rated_2015-04.csv.gz")
OUT_DIR = "results"
BIN_WIDTH = 50                
BIN_RANGE = (-600, 600)       
MIN_GAMES_PER_BIN = 200       


def main(path=TRAIN_FILE):
    if "2015-05" in path:
        sys.exit("Bu script sadece egitim ayini okur.")
    if not os.path.exists(path):
        sys.exit(f"Dosya yok: {path}  (once extract_games.py'yi calistir)")
    os.makedirs(OUT_DIR, exist_ok=True)

    df = pd.read_csv(path)
    n = len(df)
    df["diff"] = df["white_elo"] - df["black_elo"]
    df["min_elo"] = df[["white_elo", "black_elo"]].min(axis=1)

    print(f"== Genel ==\nOyun sayisi: {n:,}")
    print(f"Sonuc dagilimi: beyaz {np.mean(df.result == 1):.1%}, "
          f"beraberlik {np.mean(df.result == 0):.1%}, siyah {np.mean(df.result == -1):.1%}")

    print("\n== Hiz kategorisine gore ==")
    by_speed = df.groupby("speed").agg(
        oyun=("result", "size"),
        beraberlik=("result", lambda s: (s == 0).mean()),
        ort_reyting=("white_elo", "mean"),
    )
    print(by_speed.round(3).to_string())

    all_elo = pd.concat([df.white_elo, df.black_elo])
    print("\n== Reyting dagilimi (beyaz+siyah) ==")
    print(all_elo.describe(percentiles=[.01, .05, .25, .5, .75, .95, .99]).round(0).to_string())
    counts = all_elo.value_counts()
    around = [counts.get(r, 0) for r in range(1490, 1511)]
    print(f"\n1500 civari: tam 1500 = {counts.get(1500, 0):,}; "
          f"1490-1510 arasi komsu ortalama = {np.mean([c for r, c in zip(range(1490, 1511), around) if r != 1500]):,.0f}")
    edges = np.arange(BIN_RANGE[0], BIN_RANGE[1] + BIN_WIDTH, BIN_WIDTH)
    in_range = df[(df["diff"] >= BIN_RANGE[0]) & (df["diff"] < BIN_RANGE[1])]
    print(f"\n== Reyting farki ==\n|diff| medyan: {df['diff'].abs().median():.0f}, "
          f"%95: {df['diff'].abs().quantile(.95):.0f}")
    print(f"Kutu araligi disinda kalan oyun: {n - len(in_range):,} ({1 - len(in_range)/n:.2%})")
    binned = pd.cut(in_range["diff"], bins=edges, right=False)
    bin_counts = binned.value_counts().sort_index()
    small = bin_counts[bin_counts < MIN_GAMES_PER_BIN]
    print(f"{MIN_GAMES_PER_BIN} oyundan az kutu sayisi: {len(small)} / {len(bin_counts)}")
    if len(small):
        print("  Elenecek kutular:", ", ".join(str(i) for i in small.index))

    print("\n== Iki oyuncu da >= esik ==")
    for thr in (1800, 2000, 2200, 2400):
        print(f"  >= {thr}: {(df.min_elo >= thr).sum():,}")

    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    ax[0].hist(all_elo, bins=np.arange(600, 2900, 25), color="#4c72b0")
    ax[0].set(title="Reyting dagilimi", xlabel="Reyting", ylabel="Oyuncu-oyun sayisi")
    ax[1].hist(df["diff"].clip(-800, 800), bins=np.arange(-800, 825, 25), color="#55a868")
    ax[1].set(title="Reyting farki (beyaz - siyah)", xlabel="Fark", ylabel="Oyun sayisi")
    ax[2].bar([str(i.left) for i in bin_counts.index], bin_counts.values, color="#c44e52")
    ax[2].axhline(MIN_GAMES_PER_BIN, color="k", ls="--", lw=1)
    ax[2].set(title=f"Kutu basina oyun ({BIN_WIDTH} puanlik)", xlabel="Kutu baslangici", ylabel="Oyun")
    ax[2].set_yscale("log")
    ax[2].tick_params(axis="x", rotation=90, labelsize=7)
    fig.tight_layout()
    out = os.path.join(OUT_DIR, "01_explore.png")
    fig.savefig(out, dpi=130)
    print(f"\nGrafik: {out}")


if __name__ == "__main__":
    main(*sys.argv[1:2])