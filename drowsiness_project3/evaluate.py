"""Evaluate trained YOLOv8 weights and print everything the base paper reports:
precision, recall, F1, mAP@50, mAP@50-95 and the confusion matrix.
 
Usage (from the project folder, after training):
    python evaluate.py                          # uses models/best.pt, test split
    python evaluate.py --weights runs/detect/drowsy_v8s/weights/best.pt
    python evaluate.py --split val --conf 0.25
"""
import argparse
from pathlib import Path
 
import numpy as np
 
 
def confusion_report(cm, names):
    """cm: (nc+1, nc+1) array, rows = predicted, columns = true, last index = background."""
    labels = list(names) + ["background"]
    n = len(labels)
    w = max(len(l) for l in labels) + 2
    lines = ["", "CONFUSION MATRIX (rows = predicted, columns = true)",
             "  last column 'background' = detections where there was no real object (false alarms)",
             "  last row    'background' = real objects the model missed"]
    lines.append(" " * w + "".join(f"{l[:11]:>12}" for l in labels))
    for i, l in enumerate(labels):
        lines.append(f"{l:<{w}}" + "".join(f"{int(cm[i, j]):>12}" for j in range(n)))
 
    lines += ["", "PER-CLASS TP / FP / FN (calculated from the confusion matrix)",
              f"{'Class':<{w}}{'TP':>8}{'FP':>8}{'FN':>8}{'Precision':>12}{'Recall':>10}{'F1':>8}"]
    tot_tp = tot_fp = tot_fn = 0
    for i, l in enumerate(names):
        tp = cm[i, i]
        fp = cm[i, :].sum() - tp          # predicted as this class, but it was not
        fn = cm[:, i].sum() - tp          # this class was present, but missed / mislabeled
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * p * r / (p + r) if p + r else 0.0
        lines.append(f"{l:<{w}}{int(tp):>8}{int(fp):>8}{int(fn):>8}{p:>12.3f}{r:>10.3f}{f1:>8.3f}")
        tot_tp += tp; tot_fp += fp; tot_fn += fn
    p = tot_tp / (tot_tp + tot_fp) if tot_tp + tot_fp else 0.0
    r = tot_tp / (tot_tp + tot_fn) if tot_tp + tot_fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    lines.append(f"{'ALL':<{w}}{int(tot_tp):>8}{int(tot_fp):>8}{int(tot_fn):>8}{p:>12.3f}{r:>10.3f}{f1:>8.3f}")
    return lines
 
 
def save_confusion_png(cm, names, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
 
    labels = list(names) + ["background"]
    fig, ax = plt.subplots(figsize=(9, 8))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("True")
    ax.set_ylabel("Predicted")
    ax.set_title("Confusion matrix (counts)")
    top = cm.max() if cm.max() else 1
    for i in range(len(labels)):
        for j in range(len(labels)):
            if cm[i, j] > 0:
                ax.text(j, i, int(cm[i, j]), ha="center", va="center", fontsize=8,
                        color="white" if cm[i, j] > top / 2 else "black")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
 
 
def metrics_table(m, args):
    b = m.box
    names = [m.names[i] for i in range(len(m.names))]
    out = ["", "=" * 78, f"EVALUATION RESULTS  ({args.split} split, weights: {args.weights})", "=" * 78]
    out.append(f"{'Class':<16}{'Instances':>10}{'Precision':>11}{'Recall':>9}{'F1':>8}{'mAP@50':>9}{'mAP@50-95':>11}")
    inst = getattr(m, "nt_per_class", None)
    for k, c in enumerate(b.ap_class_index):
        n_inst = int(inst[c]) if inst is not None else 0
        out.append(f"{names[c]:<16}{n_inst:>10}{b.p[k]:>11.3f}{b.r[k]:>9.3f}{b.f1[k]:>8.3f}"
                   f"{b.ap50[k]:>9.3f}{b.ap[k]:>11.3f}")
    f1_all = 2 * b.mp * b.mr / (b.mp + b.mr) if (b.mp + b.mr) else 0.0
    out.append(f"{'ALL':<16}{'':>10}{b.mp:>11.3f}{b.mr:>9.3f}{f1_all:>8.3f}{b.map50:>9.3f}{b.map:>11.3f}")
    out += ["", "SUMMARY (same metrics as Table 4 of the base paper)",
            f"  Precision : {b.mp:.3f}", f"  Recall    : {b.mr:.3f}", f"  F1-score  : {f1_all:.3f}",
            f"  mAP@50    : {b.map50:.3f}", f"  mAP@50-95 : {b.map:.3f}"]
    return out, names
 
 
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="models/best.pt")
    ap.add_argument("--data", default="dataset/data.yaml")
    ap.add_argument("--split", default="test")
    ap.add_argument("--matrix-conf", type=float, default=0.25,
                    help="confidence threshold used for the confusion matrix (default 0.25)")
    ap.add_argument("--matrix-only", action="store_true", help="skip the metrics table, only the confusion matrix")
    ap.add_argument("--no-matrix", action="store_true", help="skip the confusion matrix, only the metrics table")
    args = ap.parse_args()
 
    from ultralytics import YOLO
 
    out, saved = [], []
    names = None
 
    # Pass 1: standard validation (conf 0.001) -> precision / recall / F1 / mAP and curves
    if not args.matrix_only:
        m = YOLO(args.weights).val(data=args.data, split=args.split, imgsz=640, plots=True)
        lines, names = metrics_table(m, args)
        out += lines
        saved.append(("metrics + curves (PR, F1, P, R)", Path(m.save_dir)))
 
    # Pass 2: confusion matrix at a realistic confidence threshold
    if not args.no_matrix:
        m2 = YOLO(args.weights).val(data=args.data, split=args.split, imgsz=640, plots=True,
                                    conf=args.matrix_conf)
        names = [m2.names[i] for i in range(len(m2.names))]
        cm_obj = getattr(m2, "confusion_matrix", None)
        sd = Path(m2.save_dir)
        if cm_obj is not None:
            cm = np.asarray(cm_obj.matrix)
            out += ["", "-" * 78, f"CONFUSION MATRIX computed at confidence threshold {args.matrix_conf}", "-" * 78]
            out += confusion_report(cm, names)
            save_confusion_png(cm, names, sd / "confusion_matrix_counts.png")
        saved.append((f"confusion matrix at conf={args.matrix_conf}", sd))
 
    text = "\n".join(out)
    print(text)
    last_dir = saved[-1][1]
    (last_dir / "metrics_report.txt").write_text(text, encoding="utf-8")
    print("\nSaved in:")
    for what, d in saved:
        print(f"  {d}   <- {what}")
    print("  confusion_matrix.png, confusion_matrix_normalized.png, confusion_matrix_counts.png: in the 'confusion matrix' folder")
    print("  PR_curve.png, F1_curve.png, P_curve.png, R_curve.png: in the 'metrics' folder")
    print(f"  metrics_report.txt: in {last_dir}")
 
 
if __name__ == "__main__":
    main()
 
