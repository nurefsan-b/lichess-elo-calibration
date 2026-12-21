import argparse
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import brentq, minimize

from calib import add_columns, calibration_table, calibration_error, large_gap_favorite

TRAIN_FILE = os.path.join("data", "lichess_db_standard_rated_2015-04.csv.gz")
OUT_DIR = "results"
EPS = 1e-12


def predict(d, c=0.0, s=1.0):
    return 1.0 / (1.0 + 10.0 ** (-(d + c) / (400.0 * s)))


def neg_loglik(params, d, y, w):
    c, s = params[0], np.exp(params[1])
    p = np.clip(predict(d, c, s), EPS, 1 - EPS)
    return -np.sum(w * (y * np.log(p) + (1 - y) * np.log(1 - p))) / np.sum(w)


def fit_m3(diff, score, x0=(0.0, 0.0)):
    k = (score * 2).astype(int)
    code = (diff.astype(int) + 3000) * 3 + k
    u, w = np.unique(code, return_counts=True)
    d = (u // 3 - 3000).astype(float)
    y = (u % 3) / 2.0
    r = minimize(neg_loglik, x0, args=(d, y, w.astype(float)), method="Nelder-Mead",
                 options=dict(xatol=1e-3, fatol=1e-11, maxiter=800))
    return float(r.x[0]), float(np.exp(r.x[1]))


def simulate_scores(rw, rb, tau, c_obs, draw_rate, m, V, seed):
    rng = np.random.default_rng(seed)
    lam = (V - tau ** 2) / V
    sd = np.sqrt(lam) * tau
    n = len(rw)
    thw = m + lam * (rw - m) + rng.normal(0, sd, n)
    thb = m + lam * (rb - m) + rng.normal(0, sd, n)
    E = predict(thw - thb, c_obs * lam, 1.0)
    p_win = np.clip((E - 0.5 * draw_rate) / (1 - draw_rate), 0, 1)
    is_draw = rng.random(n) < draw_rate
    win = rng.random(n) < p_win
    return np.where(is_draw, 0.5, win.astype(float))


def run_at(tau, rw, rb, diff, c_obs, draw_rate, m, V, seed):
    score = simulate_scores(rw, rb, tau, c_obs, draw_rate, m, V, seed)
    c_hat, s_hat = fit_m3(diff, score, x0=(c_obs, 0.0))
    return score, c_hat, s_hat


def sim_frame(rw, rb, score):
    return add_columns(pd.DataFrame(dict(white_elo=rw.astype(int), black_elo=rb.astype(int),
                                         result=(2 * score - 1))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--path", default=TRAIN_FILE)
    ap.add_argument("--exclude-1500", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if "2015-05" in a.path:
        sys.exit("DUR: 2015-05 kilitli test ayi. Bu script sadece egitim ayini okur.")
    key = "no1500" if a.exclude_1500 else "all"
    sfx = "no1500" if a.exclude_1500 else "all"
    for need in (a.path, os.path.join(OUT_DIR, "03_models.json"),
                 os.path.join(OUT_DIR, f"02_calibration_bins_{sfx}.csv")):
        if not os.path.exists(need):
            sys.exit(f"Dosya yok: {need}")
    os.makedirs(OUT_DIR, exist_ok=True)

    raw = pd.read_csv(a.path)
    if a.exclude_1500:
        raw = raw[(raw.white_elo != 1500) & (raw.black_elo != 1500)]
    rw = raw["white_elo"].to_numpy(float)
    rb = raw["black_elo"].to_numpy(float)
    diff = (rw - rb)
    draw_rate = float((raw["result"] == 0).mean())
    pooled = np.concatenate([rw, rb])
    m, V = float(pooled.mean()), float(pooled.var())

    models = json.load(open(os.path.join(OUT_DIR, "03_models.json")))[key]
    m3 = models["M3"]["params"]
    real_fav_gap = models["M1"]["favorite_gap_pp"]
    c_obs, s_obs = m3["c"], m3["s"]
    print(f"Hedef (gercek veri, M3, {key}): c = {c_obs:.2f}, s = {s_obs:.3f}")
    print(f"Gozlenen reyting: ortalama {m:.0f}, SD {np.sqrt(V):.0f}; beraberlik orani {draw_rate:.3%}")

    grid = np.arange(0, 0.9 * np.sqrt(V) + 1, 20.0)
    rows = []
    for t in grid:
        _, c_h, s_h = run_at(t, rw, rb, diff, c_obs, draw_rate, m, V, a.seed)
        rows.append(dict(tau=float(t), lam=float((V - t ** 2) / V), c_hat=c_h, s_hat=s_h))
        print(f"  tau={t:5.0f}  lam={rows[-1]['lam']:.3f}  s_hat={s_h:.3f}  c_hat={c_h:+.2f}")

    f = lambda t: run_at(t, rw, rb, diff, c_obs, draw_rate, m, V, a.seed)[2] - s_obs
    t_hi = float(grid[-1])
    result = dict(key=key, c_obs=c_obs, s_obs=s_obs, grid=rows)
    if f(0.0) >= 0 or f(t_hi) <= 0:
        print("\ns_obs, taranan tau araliginda yakalanamadi (s_hat(0) = "
              f"{rows[0]['s_hat']:.3f}, s_hat({t_hi:.0f}) = {rows[-1]['s_hat']:.3f}).")
        tau_star = None
    else:
        tau_star = float(brentq(f, 0.0, t_hi, xtol=0.25))
        lam = (V - tau_star ** 2) / V
        print(f"\nBulunan tau* = {tau_star:.1f} Elo puani (oyuncu basina gurultu SD)")
        print(f"  lam = {lam:.3f}  (gozlenen reytingin gercek guc hakkinda tasidigi pay)")
        print(f"  gercek gucun SD'si ~ {np.sqrt(V - tau_star**2):.0f} (gozlenen SD {np.sqrt(V):.0f})")
        result.update(tau_star=tau_star, lam=lam, sigma_theta=float(np.sqrt(V - tau_star ** 2)))

    real = pd.read_csv(os.path.join(OUT_DIR, f"02_calibration_bins_{sfx}.csv"))
    curves = {}
    for name, t in (("tau=0 (sadece beyaz avantaji)", 0.0), ("tau*", tau_star)):
        if t is None:
            continue
        score, _, _ = run_at(t, rw, rb, diff, c_obs, draw_rate, m, V, a.seed)
        df_s = sim_frame(rw, rb, score)
        tab = calibration_table(df_s)
        mrg = tab.merge(real[["bin_start", "gap"]], on="bin_start", suffixes=("_sim", "_real"))
        rmse = 100 * float(np.sqrt(np.mean((mrg["gap_sim"] - mrg["gap_real"]) ** 2)))
        lg = large_gap_favorite(df_s)
        curves[name] = (mrg, rmse)
        result[f"shape_{'tau_star' if t else 'tau0'}"] = dict(
            rmse_gap_pp=rmse, calibration_error_pp=100 * calibration_error(tab),
            favorite_gap_pp=100 * lg["gap"])
        print(f"\n[{name}] simule edilen M1 sapma egrisi vs gercek:")
        print(f"  egri farki (RMSE, yuzde puan): {rmse:.2f}")
        print(f"  kalibrasyon hatasi: {100*calibration_error(tab):.2f}  (gercek: "
              f"{100*np.average(real['gap'].abs(), weights=real['games']):.2f})")
        print(f"  |fark|>=200 favori sapmasi: {100*lg['gap']:+.2f}  (gercek: {real_fav_gap:+.2f})")

    result["curves"] = {
        ("tau0" if name.startswith("tau=0") else "tau_star"): dict(
            bin_start=[int(x) for x in mrg["bin_start"]],
            gap_sim=[float(x) for x in mrg["gap_sim"]],
            gap_real=[float(x) for x in mrg["gap_real"]],
            rmse_pp=rmse)
        for name, (mrg, rmse) in curves.items()}

    with open(os.path.join(OUT_DIR, f"04_noise_sim_{sfx}.json"), "w") as fh:
        json.dump(result, fh, indent=2)

    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    ax[0].plot([r["tau"] for r in rows], [r["s_hat"] for r in rows], "o-", color="#4c72b0")
    ax[0].axhline(s_obs, color="k", ls="--", lw=1, label=f"gercek s = {s_obs:.3f}")
    if tau_star is not None:
        ax[0].axvline(tau_star, color="#c44e52", ls=":", label=f"tau* = {tau_star:.0f}")
    ax[0].set(title="Simule M3 olcegi vs reyting gurultusu", xlabel="tau (Elo puani)", ylabel="s")
    ax[0].legend()
    ax[1].axhline(0, color="k", lw=1)
    ax[1].plot(real["bin_start"] + 25, 100 * real["gap"], "o-", color="k", ms=4, label="Gercek (2015-04)")
    cols = ["#dd8452", "#55a868"]
    for (name, (mrg, rmse)), col in zip(curves.items(), cols):
        ax[1].plot(mrg["bin_start"] + 25, 100 * mrg["gap_sim"], "s--", ms=4, color=col,
                   label=f"{name} (RMSE {rmse:.2f})")
    ax[1].set(title="Sapma egrisi: gozlenen - Elo beklentisi", xlabel="Reyting farki, kutu ortasi",
              ylabel="Yuzde puan")
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, f"04_noise_sim_{sfx}.png"), dpi=130)
    print(f"\nYazildi: {OUT_DIR}/04_noise_sim_{sfx}.json, .png")


if __name__ == "__main__":
    main()