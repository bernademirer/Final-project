"""Grad-CAM: model karar verirken goruntunun neresine bakiyor?

    python src/gradcam.py --model resnet50 --weights results/resnet50_best.pt \
        --tahmin results/tahmin_resnet50.csv --adet 4

--tahmin verilirse her siniftan en emin dogru tahminler ve hata_listesi_*.csv'deki ilk hatalar
secilir (hata_ornekleri.py'yi once calistirin). --dosyalar ile ad da verilebilir.
Cikti: results/sekil_gradcam_{ad}.png (ust satir goruntu, alt satir isi haritasi).

Harita, tahmin edilen sinifin skorunun son evrisim katmani aktivasyonlarina gore gradyanindan
uretilir (Selvaraju ve ark., 2017). Ek paket gerekmez. GPU varsa kullanilir; CPU'da da calisir.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train import ROOT, MODEL_NAMES, get_model, get_transforms, load_cfg  # noqa: E402

SINIF_ADI = {0: "hafif", 1: "orta", 2: "siddetli", 3: "cok siddetli"}


def hedef_katman(model, model_name: str):
    # Ciktisi sonradan yerinde (inplace) degistirilmeyen son uzamsal katman secilir.
    if model_name == "resnet50":
        return model.layer4[-1]
    if model_name == "efficientnet_b0":
        return model.features[-1]
    if model_name == "convnext_tiny":
        return model.features[-1]
    if model_name == "densenet121":
        # features ciktisina forward() icinde relu(inplace=True) uygulanir; bu yuzden denseblock4.
        return model.features.denseblock4
    raise ValueError(model_name)


class GradCAM:
    def __init__(self, model, katman):
        self.model = model
        self.aktivasyon = None
        self.gradyan = None
        katman.register_forward_hook(self._ileri)

    def _ileri(self, _modul, _girdi, cikti):
        self.aktivasyon = cikti
        cikti.register_hook(self._geri)

    def _geri(self, grad):
        self.gradyan = grad

    def __call__(self, x: torch.Tensor):
        self.model.zero_grad(set_to_none=True)
        logits = self.model(x)
        probs = logits.softmax(dim=1)[0]
        sinif = int(probs.argmax())
        logits[0, sinif].backward()
        agirlik = self.gradyan.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((agirlik * self.aktivasyon).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)
        return cam.detach().cpu().numpy(), sinif, float(probs[sinif])


def dosya_sec(args) -> pd.DataFrame:
    if args.dosyalar:
        splits = pd.read_csv(ROOT / "data" / "splits.csv").set_index("file_name")
        return pd.DataFrame(
            {"file_name": args.dosyalar, "gercek": [int(splits.level[f]) for f in args.dosyalar], "tur": "secilen"}
        )
    tahmin = pd.read_csv(ROOT / args.tahmin if not Path(args.tahmin).is_absolute() else args.tahmin)
    tahmin["guven"] = tahmin[[f"p{k}" for k in range(4)]].max(axis=1)
    dogrular = (
        tahmin[tahmin.dogru == 1]
        .sort_values("guven", ascending=False)
        .groupby("gercek")
        .head(1)
        .sort_values("gercek")
        .assign(tur="dogru")
    )
    ad = Path(args.tahmin).stem.removeprefix("tahmin_")
    hata_yolu = ROOT / "results" / f"hata_listesi_{ad}.csv"
    if hata_yolu.exists():
        hatalar = pd.read_csv(hata_yolu).head(args.adet).assign(tur="hata")
    else:
        print(f"{hata_yolu.name} yok; yalniz dogru ornekler cizilecek (once hata_ornekleri.py).")
        hatalar = pd.DataFrame(columns=["file_name", "gercek"])
    return pd.concat([dogrular[["file_name", "gercek", "tur"]], hatalar[["file_name", "gercek", "tur"]]])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=MODEL_NAMES)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--tahmin", default=None, help="evaluate.py ciktisi tahmin_*.csv")
    parser.add_argument("--dosyalar", nargs="*", default=None)
    parser.add_argument("--adet", type=int, default=4, help="cizilecek hata sayisi")
    parser.add_argument("--image-dir", default="data/images")
    parser.add_argument("--ad", default=None, help="cikti adi; verilmezse tahmin dosyasindan")
    args = parser.parse_args()
    if not args.tahmin and not args.dosyalar:
        raise SystemExit("--tahmin ya da --dosyalar verin.")

    cfg = load_cfg()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weights = Path(args.weights) if Path(args.weights).is_absolute() else ROOT / args.weights
    blob = torch.load(weights, map_location=device, weights_only=False)
    image_size = blob.get("image_size") if isinstance(blob, dict) else None
    model = get_model(args.model).to(device)
    state = blob["state_dict"] if isinstance(blob, dict) and "state_dict" in blob else blob
    model.load_state_dict(state)
    model.eval()
    cam = GradCAM(model, hedef_katman(model, args.model))
    transform = get_transforms(False, False, cfg, image_size)
    size = int(image_size or cfg["image_size"])

    image_dir = Path(args.image_dir) if Path(args.image_dir).is_absolute() else ROOT / args.image_dir
    secim = dosya_sec(args)
    n = len(secim)
    fig, axes = plt.subplots(2, n, figsize=(2.8 * n, 6.2), squeeze=False)
    for j, row in enumerate(secim.itertuples(index=False)):
        img = Image.open(image_dir / row.file_name).convert("RGB")
        x = transform(img).unsqueeze(0).to(device)
        harita, sinif, guven = cam(x)
        gorunen = np.asarray(img.resize((size, size))) / 255.0
        axes[0, j].imshow(gorunen)
        axes[1, j].imshow(gorunen)
        axes[1, j].imshow(harita, cmap="jet", alpha=0.45)
        renk = "darkgreen" if sinif == int(row.gercek) else "darkred"
        axes[0, j].set_title(
            f"{row.file_name}\ngercek {row.gercek} ({SINIF_ADI[int(row.gercek)]})\n"
            f"tahmin {sinif} ({SINIF_ADI[sinif]}), {guven:.2f}",
            fontsize=8,
            color=renk,
        )
        for ax in axes[:, j]:
            ax.axis("off")
    ad = args.ad or (Path(args.tahmin).stem.removeprefix("tahmin_") if args.tahmin else args.model)
    fig.suptitle(f"Grad-CAM: {ad} (yesil dogru, kirmizi hata)", fontsize=11)
    fig.tight_layout()
    out = ROOT / "results" / f"sekil_gradcam_{ad}.png"
    fig.savefig(out, dpi=120)
    plt.close(fig)
    print("sekil", out)


if __name__ == "__main__":
    main()
