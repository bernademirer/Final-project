"""Hata analizi: yanlis siniflanan test goruntuleri ve hatalarin Hayashi sinirlarina yakinligi.

    python src/hata_ornekleri.py --tahmin results/tahmin_resnet50.csv
    python src/hata_ornekleri.py --tahmin results/tahmin_resnet50.csv --adet 10 --image-dir data/images

Girdi evaluate.py'nin yazdigi tahmin_*.csv ve data/splits.csv'deki lezyon sayisidir.
Ciktilar (X = tahmin dosyasinin adi):
    results/hata_listesi_X.csv     butun hatalar: gercek, tahmin, guven, lezyon sayisi, sinira uzaklik
    results/hata_sinir_X.csv       hata orani, lezyon sayisinin sinifin sinirina uzakligina gore
    results/sekil_hata_ornekleri_X.png   secilen hatalar (goruntuler varsa)

Neden sinir: siddet etiketi lezyon sayisindan gelir (0: 1-5, 1: 6-20, 2: 21-50, 3: 51+).
Sayisi sinira yakin bir goruntu (ornegin 20 lezyonlu "orta") komsu siniftan gorsel olarak
ayirt edilemeyebilir. Hatalar sinirda toplaniyorsa bu, modelden cok etiket tanimindan gelir.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
SINIF_ADI = {0: "hafif", 1: "orta", 2: "siddetli", 3: "cok siddetli"}
ARALIK = {0: (1, 5), 1: (6, 20), 2: (21, 50), 3: (51, None)}


def sinira_uzaklik(sinif: int, sayi: int) -> int:
    """Lezyon sayisinin kendi sinifinin en yakin komsu sinirina uzakligi (lezyon cinsinden)."""
    alt, ust = ARALIK[sinif]
    uzakliklar = []
    if sinif > 0:
        uzakliklar.append(sayi - alt)
    if ust is not None:
        uzakliklar.append(ust - sayi)
    return int(min(uzakliklar))


def sinir_grubu(uzaklik: int) -> str:
    if uzaklik <= 1:
        return "0-1 (sinirda)"
    if uzaklik <= 3:
        return "2-3"
    return "4+"


def ornek_sec(hatalar: pd.DataFrame, adet: int) -> pd.DataFrame:
    """Once uzak hatalar (2+ sinif kayma), sonra her gercek->tahmin cifti icin en emin hata.

    Boylece secim tek bir karisiklik turuyle dolmaz; sunumda farkli hata tipleri gorunur.
    """
    hatalar = hatalar.sort_values(["kayma", "guven"], ascending=[False, False])
    secilen = []
    gorulen = set()
    for _, row in hatalar.iterrows():
        cift = (row.gercek, row.tahmin)
        if cift not in gorulen:
            secilen.append(row)
            gorulen.add(cift)
        if len(secilen) >= adet:
            break
    if len(secilen) < adet:
        kalan = hatalar[~hatalar.file_name.isin([r.file_name for r in secilen])]
        secilen.extend(r for _, r in kalan.head(adet - len(secilen)).iterrows())
    return pd.DataFrame(secilen)


def sekil(secilen: pd.DataFrame, image_dir: Path, path: Path, baslik: str) -> bool:
    mevcut = [r for _, r in secilen.iterrows() if (image_dir / r.file_name).exists()]
    if not mevcut:
        print(f"{image_dir} icinde goruntu yok; sekil atlandi (liste CSV'si yine yazildi).")
        return False
    sutun = 5
    satir = (len(mevcut) + sutun - 1) // sutun
    fig, axes = plt.subplots(satir, sutun, figsize=(3.2 * sutun, 3.6 * satir))
    axes = [axes] if satir * sutun == 1 else list(getattr(axes, "flat", axes))
    for ax in axes:
        ax.axis("off")
    for ax, r in zip(axes, mevcut):
        img = Image.open(image_dir / r.file_name).convert("RGB")
        img.thumbnail((512, 512))
        ax.imshow(img)
        ax.set_title(
            f"{r.file_name}\ngercek {r.gercek} ({SINIF_ADI[r.gercek]}), {r.num_lesions} lezyon\n"
            f"tahmin {r.tahmin} ({SINIF_ADI[r.tahmin]}), guven {r.guven:.2f}",
            fontsize=8,
            color="darkred" if r.kayma >= 2 else "black",
        )
    fig.suptitle(baslik, fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return True


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tahmin", required=True, help="evaluate.py ciktisi tahmin_*.csv")
    parser.add_argument("--split", default="data/splits.csv")
    parser.add_argument("--image-dir", default="data/images")
    parser.add_argument("--adet", type=int, default=10)
    args = parser.parse_args()

    tahmin_yolu = Path(args.tahmin) if Path(args.tahmin).is_absolute() else ROOT / args.tahmin
    ad = tahmin_yolu.stem.removeprefix("tahmin_")
    image_dir = Path(args.image_dir) if Path(args.image_dir).is_absolute() else ROOT / args.image_dir

    tahmin = pd.read_csv(tahmin_yolu)
    splits = pd.read_csv(ROOT / args.split)[["file_name", "num_lesions", "level"]]
    df = tahmin.merge(splits, on="file_name", how="left", validate="one_to_one")
    if df.num_lesions.isna().any():
        raise SystemExit("Bazi tahmin dosyalari splits.csv'de yok.")
    if not (df.level == df.gercek).all():
        raise SystemExit("Tahmin dosyasindaki gercek etiket splits.csv ile uyusmuyor.")

    prob_sutunlari = [f"p{k}" for k in range(4)]
    df["guven"] = df[prob_sutunlari].max(axis=1)
    df["kayma"] = (df.tahmin - df.gercek).abs()
    df["sinira_uzaklik"] = [sinira_uzaklik(g, int(s)) for g, s in zip(df.gercek, df.num_lesions)]
    df["sinir_grubu"] = df.sinira_uzaklik.map(sinir_grubu)

    hatalar = df[df.tahmin != df.gercek].copy()
    hatalar.drop(columns=["level"]).sort_values(["kayma", "guven"], ascending=False).to_csv(
        RESULTS / f"hata_listesi_{ad}.csv", index=False
    )

    sinir = (
        df.groupby("sinir_grubu")
        .agg(goruntu=("file_name", "size"), hata=("dogru", lambda s: int((s == 0).sum())))
        .reset_index()
    )
    sinir["hata_orani"] = (sinir.hata / sinir.goruntu).round(4)
    sinir.to_csv(RESULTS / f"hata_sinir_{ad}.csv", index=False)

    print(f"{ad}: {len(df)} test goruntusu, {len(hatalar)} hata")
    print("Kayma dagilimi (|gercek - tahmin|):", hatalar.kayma.value_counts().sort_index().to_dict())
    print("Komsu sinifa kayan hata orani: " f"{(hatalar.kayma == 1).mean():.2%}")
    print("\nHata orani, lezyon sayisinin sinifin sinirina uzakligina gore:")
    print(sinir.to_string(index=False))

    secilen = ornek_sec(hatalar, args.adet)
    print(f"\nSecilen {len(secilen)} hata ornegi:")
    print(secilen[["file_name", "gercek", "tahmin", "guven", "num_lesions", "sinira_uzaklik"]].to_string(index=False))
    yol = RESULTS / f"sekil_hata_ornekleri_{ad}.png"
    if sekil(secilen, image_dir, yol, f"Hata ornekleri: {ad} (test, fold 0)"):
        print("sekil", yol)


if __name__ == "__main__":
    main()
