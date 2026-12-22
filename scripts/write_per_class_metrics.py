"""Write a per-class precision/recall/F1 report from benchmark scores."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", required=True)
    parser.add_argument("--run", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    scores_path = Path(args.scores)
    scores = json.loads(scores_path.read_text(encoding="utf-8"))
    run = scores["e2e_task"][args.run]
    classes = scores["label_space"]["classes"]
    cm = np.asarray(run["confusion_matrix"], dtype=np.int64)
    n_class = len(classes)
    block = cm[:, :n_class]
    tp = np.diag(block).astype(float)
    fp = block.sum(axis=0).astype(float) - tp
    support = cm.sum(axis=1).astype(float)
    fn = support - tp
    precision = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0)
    recall = np.divide(tp, tp + fn, out=np.zeros_like(tp), where=(tp + fn) > 0)
    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros_like(tp),
        where=(precision + recall) > 0,
    )

    lines = [
        f"# Per-class metrics: {args.run}",
        "",
        f"Source: `{scores_path.as_posix()}`",
        "",
        "| Class | Support | Precision | Recall | F1 |",
        "|---|---:|---:|---:|---:|",
    ]
    for index, label in enumerate(classes):
        lines.append(
            f"| {label} | {int(support[index])} | {precision[index]:.6f} | "
            f"{recall[index]:.6f} | {f1[index]:.6f} |"
        )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
