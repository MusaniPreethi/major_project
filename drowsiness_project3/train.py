"""Train YOLOv8 on the prepared dataset. Results go to runs/detect/<name>; the best model is
copied automatically to models/best.pt.

    python train.py                    # GPU if available (else CPU), 100 epochs
    python train.py --epochs 30
    python train.py --model yolov8n.pt --imgsz 416 --fraction 0.2 --epochs 20   # quick CPU test
"""
import argparse
import shutil
from pathlib import Path

BASE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="yolov8s.pt")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--fraction", type=float, default=1.0, help="use only this fraction of the training images")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--name", default="drowsy_v8s")
    args = ap.parse_args()

    import torch
    from ultralytics import YOLO

    data = BASE / "dataset" / "data.yaml"
    if not data.exists() or "TEMPLATE-PLACEHOLDER" in data.read_text(encoding="utf-8", errors="ignore"):
        raise SystemExit("Run  python prepare_dataset.py  first (after extracting the dataset into dataset/).")

    gpu = torch.cuda.is_available()
    print("GPU available:", gpu, "-> training on", "GPU" if gpu else "CPU (slow! use a small test or Colab)")

    model = YOLO(args.model)
    model.train(
        data=str(data), epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
        fraction=args.fraction, workers=args.workers, device=0 if gpu else "cpu",
        optimizer="SGD", lr0=0.01, momentum=0.9, weight_decay=0.005, warmup_epochs=3, patience=30,
        name=args.name, exist_ok=True,
        fliplr=0.5, flipud=0.0, degrees=10, shear=2.0, hsv_h=0.015, hsv_s=0.5, hsv_v=0.4, mosaic=1.0,
    )
    save_dir = Path(model.trainer.save_dir)
    best = save_dir / "weights" / "best.pt"
    print("Run folder:", save_dir)
    if best.exists():
        (BASE / "models").mkdir(exist_ok=True)
        shutil.copy(best, BASE / "models" / "best.pt")
        print("Copied best model to models/best.pt")
    print("Next: python evaluate.py   then   python main.py")


if __name__ == "__main__":      # required on Windows (data-loader workers)
    main()
