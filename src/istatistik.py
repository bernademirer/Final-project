"""Test skorlari icin belirsizlik: bootstrap guven araligi ve model ciftleri icin McNemar.

    python src/istatistik.py                       # results/tahmin_*.csv (val haric) hepsi
    python src/istatistik.py results/tahmin_resnet50.csv results/tahmin_resnet50_aug_off.csv

Girdi evaluate.py'nin yazdigi tahmin_*.csv dosyalaridir. Yeniden egitim veya GPU gerekmez.
Ciktilar:
    results/istatistik_ozet.csv    model basina macro-F1, dogruluk ve %95 bootstrap araligi
    results/istatistik_ciftler.csv model ciftleri: macro-F1 farki, farkin %95 araligi, McNemar p
    results/sekil_guven_araligi.png

Yontem: 292 test goruntusu yerine koyarak 2000 kez yeniden orneklenir (tohum 42).
Ciftlerde iki model ayni orneklemle olculur (eslestirilmis bootstrap); farkin araligi
0'i iceriyorsa fark bu test kumesiyle ayirt edilemez. McNemar, iki modelin yalniz
birinin dogru bildigi goruntu sayilarini karsilastirir (kesin binom testi).
"""

from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
LABELS = [0, 1, 2, 3]
TEKRAR = 2000
TOHUM = 42


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(f1_score(y_true, y_pred, average="macro", labels=LABELS, zero_division=0))


def model_adi(path: Path) -> str:
    return path.stem[len("tahmin_"):] if path.stem.startswith("tahmin_") else path.stem


def oku(paths: list[Path]) -> dict[str, pd.DataFrame]:
    tablolar = {}
    for path in paths:
        df = pd.read_csv(path).sort_values("file_name").reset_index(drop=True)
        tablolar[model_adi(path)] = df
    return tablolar


def ayni_goruntuler(tablolar: dict[str, pd.DataFrame]) -> None:
    ilk_ad, ilk = next(iter(tablolar.items()))
    for ad, df in tablolar.items():
        if not ilk.file_name.equals(df.file_name) or not ilk.gercek.equals(df.gercek):
            raise SystemExit(f"{ad} ile {ilk_ad} ayni goruntu kumesinde olculmemis.")


def ozet(tablolar: dict[str, pd.DataFrame], indeksler: np.ndarray) -> pd.DataFrame:
    satirlar = []
    for ad, df in tablolar.items():
        y, p = df.gercek.to_numpy(), df.tahmin.to_numpy()
        orneklem = np.array([macro_f1(y[i], p[i]) for i in indeksler])
        alt, ust = np.percentile(orneklem, [2.5, 97.5])
        satirlar.append(
            {
                "model": ad,
                "n": len(df),
                "macro_f1": round(macro_f1(y, p), 4),
                "f1_alt_95": round(float(alt), 4),
                "f1_ust_95": round(float(ust), 4),
                "dogruluk": round(float((y == p).mean()), 4),
            }
        )
    return pd.DataFrame(satirlar)


def ciftler(tablolar: dict[str, pd.DataFrame], indeksler: np.ndarray) -> pd.DataFrame:
    satirlar = []
    for (a, da), (b, db) in itertools.combinations(tablolar.items(), 2):
        y = da.gercek.to_numpy()
        pa, pb = da.tahmin.to_numpy(), db.tahmin.to_numpy()
        farklar = np.array([macro_f1(y[i], pa[i]) - macro_f1(y[i], pb[i]) for i in indeksler])
        alt, ust = np.percentile(farklar, [2.5, 97.5])
        yalniz_a = int(((pa == y) & (pb != y)).sum())
        yalniz_b = int(((pa != y) & (pb == y)).sum())
        uyusmayan = yalniz_a + yalniz_b
        p = binomtest(yalniz_a, uyusmayan, 0.5).pvalue if uyusmayan else 1.0
        satirlar.append(
            {
                "model_a": a,
                "model_b": b,
                "f1_fark_a_eksi_b": round(macro_f1(y, pa) - macro_f1(y, pb), 4),
                "fark_alt_95": round(float(alt), 4),
                "fark_ust_95": round(float(ust), 4),
                "aralik_0_iceriyor": bool(alt <= 0 <= ust),
                "yalniz_a_dogru": yalniz_a,
                "yalniz_b_dogru": yalniz_b,
                "mcnemar_p": round(float(p), 4),
            }
        )
    return pd.DataFrame(satirlar)


def sekil(df: pd.DataFrame, path: Path) -> None:
    df = df.sort_values("macro_f1")
    fig, ax = plt.subplots(figsize=(8, 0.45 * len(df) + 1.5))
    y = np.arange(len(df))
    ax.errorbar(
        df.macro_f1,
        y,
        xerr=[df.macro_f1 - df.f1_alt_95, df.f1_ust_95 - df.macro_f1],
        fmt="o",
        color="steelblue",
        ecolor="gray",
        capsize=4,
    )
    for yi, (_, r) in zip(y, df.iterrows()):
        ax.text(r.f1_ust_95 + 0.005, yi, f"{r.macro_f1:.3f}", va="center", fontsize=8)
    ax.set_yticks(y)
    ax.set_yticklabels(df.model)
    ax.set_xlabel("Test macro-F1 (%95 bootstrap araligi)")
    ax.set_title(f"Test skorlarinin belirsizligi (n={int(df.n.iloc[0])}, {TEKRAR} tekrar)")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("dosyalar", nargs="*", help="tahmin_*.csv dosyalari")
    parser.add_argument("--ek", default="", help="cikti dosya adlarina eklenecek son ek")
    args = parser.parse_args()

    if args.dosyalar:
        paths = [Path(p) if Path(p).is_absolute() else ROOT / p for p in args.dosyalar]
    else:
        paths = sorted(p for p in RESULTS.glob("tahmin_*.csv") if not p.stem.endswith("_val"))
    if not paths:
        raise SystemExit("tahmin_*.csv yok. Once evaluate.py ile test olcumu yapin.")

    tablolar = oku(paths)
    ayni_goruntuler(tablolar)
    n = len(next(iter(tablolar.values())))
    rng = np.random.default_rng(TOHUM)
    indeksler = rng.integers(0, n, size=(TEKRAR, n))

    oz = ozet(tablolar, indeksler)
    oz.to_csv(RESULTS / f"istatistik_ozet{args.ek}.csv", index=False)
    sekil(oz, RESULTS / f"sekil_guven_araligi{args.ek}.png")
    pd.set_option("display.width", 200)
    print(oz.to_string(index=False))

    if len(tablolar) > 1:
        cf = ciftler(tablolar, indeksler)
        cf.to_csv(RESULTS / f"istatistik_ciftler{args.ek}.csv", index=False)
        print()
        print(cf.to_string(index=False))
    print("istatistik dosyalari results/ altina yazildi.")


if __name__ == "__main__":
    main()
