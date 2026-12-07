"""Test olcumu. results.csv yalniz --write-csv ile guncellenir.

    python src/evaluate.py --model efficientnet_b0 --weights results/efficientnet_b0_best.pt --split test
    python src/evaluate.py --model efficientnet_b0 --weights results/efficientnet_b0_best.pt --split test --write-csv

Asama 2: --name satir ve matris adini belirler, --tta yatay cevrilmis goruntunun
olasiligini da ortalar (satir adina _tta eklenir). Girdi boyutu agirlik dosyasindan okunur.
    python src/evaluate.py --model convnext_tiny --weights results/convnext_tiny_asama2.pt --name convnext_tiny_asama2 --tta --write-csv
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train import ROOT, MODEL_NAMES, AcneSplit, get_model, get_transforms, load_cfg, read_splits  # noqa: E402

HEADER = [
    "model",
    "dogruluk",
    "macro_f1",
    "recall_0",
    "recall_1",
    "recall_2",
    "recall_3",
    "epoch",
    "sure_dk",
]
LABELS = [0, 1, 2, 3]


def upsert_csv(path: Path, values: list[str]) -> None:
    rows = []
    if path.exists():
        with path.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.reader(handle))
    if not rows:
        rows = [HEADER]
    model_index = rows[0].index("model")
    replaced = False
    for row in rows[1:]:
        if row and row[model_index] == values[0]:
            row[:] = values
            replaced = True
            break
    if not replaced:
        rows.append(values)
    with path.open("w", newline="", encoding="utf-8") as handle:
        csv.writer(handle).writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=MODEL_NAMES)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--csv", default="data/splits.csv")
    parser.add_argument("--image-dir", default="data/images")
    parser.add_argument("--write-csv", action="store_true")
    parser.add_argument("--name", default=None, help="results.csv satiri ve matris adi")
    parser.add_argument("--tta", action="store_true", help="yatay cevirme ile test sirasinda artirma")
    args = parser.parse_args()
    if args.write_csv and args.split != "test":
        raise SystemExit("results.csv yalniz test olcumu tutar. --write-csv ile --split test kullanin.")

    cfg = load_cfg()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    blob = torch.load(ROOT / args.weights, map_location=device, weights_only=False)
    image_size = blob.get("image_size") if isinstance(blob, dict) else None
    frame = read_splits(ROOT / args.csv)
    image_dir = Path(args.image_dir)
    if not image_dir.is_absolute():
        image_dir = ROOT / image_dir
    dataset = AcneSplit(
        frame[frame.kume == args.split],
        image_dir,
        get_transforms(False, False, cfg, image_size),
    )
    loader = DataLoader(
        dataset,
        batch_size=int(cfg["batch_size"]),
        shuffle=False,
        num_workers=int(cfg["num_workers"]),
    )
    model = get_model(args.model).to(device)
    state = blob["state_dict"] if isinstance(blob, dict) and "state_dict" in blob else blob
    model.load_state_dict(state)
    model.eval()

    y_true = []
    y_pred = []
    y_prob = []
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            probs = model(images).softmax(dim=1)
            if args.tta:
                probs = (probs + model(torch.flip(images, dims=[3])).softmax(dim=1)) / 2
            y_true.extend(labels.tolist())
            y_pred.extend(probs.argmax(dim=1).cpu().tolist())
            y_prob.extend(probs.cpu().tolist())

    recalls = recall_score(y_true, y_pred, average=None, labels=LABELS, zero_division=0)
    accuracy = float(accuracy_score(y_true, y_pred))
    score = float(f1_score(y_true, y_pred, average="macro", labels=LABELS, zero_division=0))
    matrix = confusion_matrix(y_true, y_pred, labels=LABELS)
    print(f"dogruluk {accuracy:.4f}")
    print(f"macro_f1 {score:.4f}")
    for index, value in enumerate(recalls):
        print(f"recall_{index} {float(value):.4f}")

    aug_off = "aug_off" in Path(args.weights).name
    tta_suffix = "_tta" if args.tta else ""
    if args.name:
        cm_name = f"cm_{args.name}{tta_suffix}.png"
    else:
        cm_name = f"cm_{args.model}_aug_off{tta_suffix}.png" if aug_off else f"cm_{args.model}{tta_suffix}.png"
    if args.split != "test":
        cm_name = cm_name.replace(".png", f"_{args.split}.png")
    fig, axis = plt.subplots(figsize=(4.5, 4))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=LABELS,
        yticklabels=LABELS,
        ax=axis,
    )
    axis.set_xlabel("tahmin")
    axis.set_ylabel("gercek")
    fig.tight_layout()
    out = ROOT / "results"
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / cm_name, dpi=120)
    plt.close(fig)
    print("matris", out / cm_name)

    # Goruntu basina tahmin: hata analizi, Grad-CAM ve bootstrap bu dosyayi okur.
    # Ad, karisiklik matrisiyle ayni kuraldan gelir: cm_X.png -> tahmin_X.csv
    pred_name = "tahmin_" + cm_name[len("cm_"):].replace(".png", ".csv")
    pred_rows = [
        {
            "file_name": name,
            "gercek": true,
            "tahmin": pred,
            "dogru": int(true == pred),
            **{f"p{k}": round(float(prob[k]), 6) for k in LABELS},
        }
        for name, true, pred, prob in zip(dataset.frame.file_name, y_true, y_pred, y_prob)
    ]
    pd.DataFrame(pred_rows).to_csv(out / pred_name, index=False)
    print("tahminler", out / pred_name)

    if not args.write_csv:
        print("results.csv yazilmadi. Kalici satir icin --write-csv ekleyin.")
        return

    if args.name:
        row_name = args.name + tta_suffix
    else:
        row_name = f"{args.model}_aug_off" if aug_off else args.model
        if row_name == f"{args.model}_aug_off":
            row_name = "kazanan_aug_off"
        row_name += tta_suffix
    epoch = blob.get("epoch", "") if isinstance(blob, dict) else ""
    minutes = ""
    if isinstance(blob, dict) and "minutes" in blob:
        minutes = f"{float(blob['minutes']):.2f}"
    upsert_csv(
        out / "results.csv",
        [
            row_name,
            f"{accuracy:.4f}",
            f"{score:.4f}",
            *[f"{float(value):.4f}" for value in recalls],
            str(epoch),
            minutes,
        ],
    )
    print("satir guncellendi", row_name)


if __name__ == "__main__":
    main()
