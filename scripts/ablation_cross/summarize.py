#!/usr/bin/env python3
"""
Aggregate FID results from all cross-setting ablation runs (01..15) into
Markdown and CSV summary tables.

Usage:
    python scripts/ablation_cross/summarize.py --output-root outputs/ablation_cross
"""
from __future__ import annotations

import argparse
import csv
import json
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
    ("09_ot_linear_cfm", "OT (Exact)", "Linear", "CFM", "3.13", "Run"),
    ("10_ot_linear_contrastive", "OT (Exact)", "Linear", "Contrastive", "Run", "Run"),
    ("11_ot_triangle_cfm", "OT (Exact)", "Triangle", "CFM", "Run", "Run"),
    ("12_ot_triangle_contrastive", "OT (Exact)", "Triangle", "Contrastive", "Run", "Run"),
    ("13_ind_linear_sc", "Independent", "Linear", "SC", "3.55", "Run"),
    ("14_ind_triangle_sc", "Independent", "Triangle", "SC", "Run", "Run"),
    ("15_ind_brownian_cfm", "Independent", "Brownian", "CFM", "188.42", "-"),
]


def _fmt(val: float | None) -> str:
    if val is None:
        return "-"
    return f"{val:.2f}"


def _extract_fid(data: dict | None, w: str, solver: str, steps: int = 30) -> float | None:
    if not data:
        return None
    w_dict = data.get("results", {}).get(f"w={w}", {})
    key = f"{solver}_{steps}"
    if key in w_dict and w_dict[key].get("fid") is not None:
        return float(w_dict[key]["fid"])
    if steps == 30:
        for entry in w_dict.values():
            if isinstance(entry, dict) and entry.get("solver") == solver and entry.get("steps") == 30 and entry.get("fid") is not None:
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
                "euler30_w1": _fmt(_extract_fid(data, "1.0", "euler", 30)),
                "heun30_w1": _fmt(_extract_fid(data, "1.0", "heun", 30)),
                "euler_em30_w1": _fmt(_extract_fid(data, "1.0", "euler_maruyama", 30)),
                "euler1000_w1": _fmt(_extract_fid(data, "1.0", "euler", 1000)),
                "euler_em1000_w1": _fmt(_extract_fid(data, "1.0", "euler_maruyama", 1000)),
                "checkpoint": ckpt,
            }
        )

    md_lines = [
        "# Cross-Setting Ablation FID Summary (MNIST U-Net, w=1.0, Test n=10000)",
        "",
        "| ID | Coupling | Path | Loss | Euler-30 | Heun-30 | Euler*-30 | Euler-1000 | Euler*-1000 | Best Ckpt |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for r in rows:
        md_lines.append(
            f"| `{r['exp_id']}` | {r['coupling']} | {r['path']} | {r['loss']} "
            f"| {r['euler30_w1']} | {r['heun30_w1']} | {r['euler_em30_w1']} "
            f"| {r['euler1000_w1']} | {r['euler_em1000_w1']} "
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
