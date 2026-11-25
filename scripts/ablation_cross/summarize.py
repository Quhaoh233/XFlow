#!/usr/bin/env python3
"""
Aggregate FID results from all 2x2x2x2 cross-setting ablation runs into
Markdown and CSV summary tables.

Usage:
    python scripts/ablation_cross/summarize.py --output-root outputs/ablation_cross
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

EXPERIMENTS = [
    ("01_ind_linear_cfm", "Independent", "Linear", "CFM", "3.28", "2.64"),
    ("02_ind_linear_contrastive", "Independent", "Linear", "Contrastive", "2.52", "Run"),
    ("03_cond_linear_cfm", "Conditional (0.01)", "Linear", "CFM", "2.82", "Run"),
    ("04_cond_linear_contrastive", "Conditional (0.01)", "Linear", "Contrastive", "Run first", "Run"),
    ("05_ind_triangle_cfm", "Independent", "Triangle", "CFM", "3.99", "Run"),
    ("06_ind_triangle_contrastive", "Independent", "Triangle", "Contrastive", "Run", "Run"),
    ("07_cond_triangle_cfm", "Conditional (0.01)", "Triangle", "CFM", "Run", "Run"),
    ("08_cond_triangle_contrastive", "Conditional (0.01)", "Triangle", "Contrastive", "Run", "Run"),
]


def _fmt(val: float | None) -> str:
    if val is None:
        return "-"
    return f"{val:.2f}"


def _extract_fid(data: dict | None, w: str, solver: str) -> float | None:
    if not data:
        return None
    w_dict = data.get("results", {}).get(f"w={w}", {})
    # Prefer 30-step entry; fall back to any matching solver key (e.g. smoke steps=5)
    if f"{solver}_30" in w_dict and w_dict[f"{solver}_30"].get("fid") is not None:
        return float(w_dict[f"{solver}_30"]["fid"])
    for entry in w_dict.values():
        if isinstance(entry, dict) and entry.get("solver") == solver and entry.get("fid") is not None:
            return float(entry["fid"])
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize cross-setting ablation FID results")
    parser.add_argument(
        "--output-root",
        type=str,
        default="outputs/ablation_cross",
        help="Directory containing per-experiment subdirectories",
    )
    args = parser.parse_args()

    out_root = Path(args.output_root)
    rows: list[dict[str, str]] = []

    for exp_id, coupling, path_name, loss_name, paper_euler, paper_heun in EXPERIMENTS:
        json_path = out_root / exp_id / "eval_results.json"
        data = None
        if json_path.is_file():
            with open(json_path, "r", encoding="utf-8") as f:
                data = json.load(f)

        ckpt = Path(data["checkpoint"]).name if data and data.get("checkpoint") else "-"
        rows.append(
            {
                "exp_id": exp_id,
                "coupling": coupling,
                "path": path_name,
                "loss": loss_name,
                "paper_euler30": paper_euler,
                "paper_heun30": paper_heun,
                "w07_euler30": _fmt(_extract_fid(data, "0.7", "euler")),
                "w07_heun30": _fmt(_extract_fid(data, "0.7", "heun")),
                "w10_euler30": _fmt(_extract_fid(data, "1.0", "euler")),
                "w10_heun30": _fmt(_extract_fid(data, "1.0", "heun")),
                "checkpoint": ckpt,
            }
        )

    md_lines = [
        "# Cross-Setting Ablation FID Summary (MNIST U-Net, 30 Steps, Test n=10000)",
        "",
        "| ID | Coupling | Path | Loss | Paper Euler-30 | Paper Heun-30 | Euler-30 (w=0.7) | Heun-30 (w=0.7) | Euler-30 (w=1.0) | Heun-30 (w=1.0) | Best Ckpt |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in rows:
        md_lines.append(
            f"| `{r['exp_id']}` | {r['coupling']} | {r['path']} | {r['loss']} "
            f"| {r['paper_euler30']} | {r['paper_heun30']} "
            f"| {r['w07_euler30']} | {r['w07_heun30']} "
            f"| {r['w10_euler30']} | {r['w10_heun30']} "
            f"| `{r['checkpoint']}` |"
        )
    md_text = "\n".join(md_lines) + "\n"

    print(md_text)

    if out_root.exists():
        md_path = out_root / "summary.md"
        csv_path = out_root / "summary.csv"
        md_path.write_text(md_text, encoding="utf-8")
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"Wrote {md_path} and {csv_path}")


if __name__ == "__main__":
    main()
