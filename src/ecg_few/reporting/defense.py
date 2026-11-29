"""Render presentation evidence from a preserved aggregate snapshot."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

MODEL = "google/gemma-4-E4B-it"


def _standard_rows(source: dict) -> list[dict]:
    return sorted(
        (
            row
            for row in source["rows"]
            if row.get("model") == MODEL and row["condition"] == "estandar"
        ),
        key=lambda row: int(row["k"]),
    )


def render_transfer_evidence(snapshot_path: Path, destination: Path) -> dict:
    """Write two vector figures without reading or modifying experiment runs."""
    snapshot = json.loads(snapshot_path.read_text(encoding="utf-8"))
    sources = snapshot["files"]
    series = {key: _standard_rows(sources[key]) for key in ("vlm_sim", "vlm_transfer")}
    destination.mkdir(parents=True, exist_ok=True)
    style = {
        "font.family": "serif",
        "font.serif": ["DejaVu Serif"],
        "font.size": 12,
        "axes.labelsize": 12,
        "axes.titlesize": 13,
        "pdf.fonttype": 42,
        "axes.spines.top": True,
        "axes.spines.right": True,
    }
    curve_name = "icl_simulator_context_standard.pdf"
    matrix_name = "gemma_transfer_standard_confusions.pdf"
    selected = [next(row for row in series["vlm_transfer"] if int(row["k"]) == k) for k in (4, 32)]
    with plt.rc_context(style):
        fig, ax = plt.subplots(figsize=(9.5, 4.7))
        for key, label, color, line in (
            ("vlm_sim", "Simulador", "#2E7D32", "-"),
            ("vlm_transfer", "HUCA, contexto del simulador", "#666666", ":"),
        ):
            rows = series[key]
            ax.errorbar(
                [int(row["k"]) for row in rows],
                [float(row["balanced_accuracy_mean"]) for row in rows],
                yerr=[float(row["balanced_accuracy_std"]) for row in rows],
                marker="o",
                color=color,
                linestyle=line,
                linewidth=1.8,
                capsize=3,
                label=label,
            )
        ax.set(ylim=(0.42, 0.96), xlim=(0.5, 33.5))
        ax.set_xticks([2, 4, 8, 16, 32])
        ax.set_xlabel("Número de ejemplos $K$")
        ax.set_ylabel("Exactitud balanceada (BA)")
        ax.set_title("Gemma 4 estándar", pad=10)
        ax.grid(color="#B8B8B8", alpha=0.65, linewidth=0.7)
        fig.legend(loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.52, 1.01))
        fig.subplots_adjust(left=0.10, right=0.98, bottom=0.15, top=0.84)
        fig.savefig(destination / curve_name)
        plt.close(fig)

        fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.6))
        for ax, row in zip(axes, selected, strict=True):
            counts = np.array([[int(row["tn"]), int(row["fp"])], [int(row["fn"]), int(row["tp"])]])
            percentages = counts / counts.sum(axis=1, keepdims=True) * 100
            ax.imshow(percentages, cmap="Blues", vmin=0, vmax=100)
            ax.set_xticks([0, 1], labels=["Negativo", "Positivo"])
            ax.set_yticks([0, 1], labels=["Negativo", "Positivo"])
            ax.set_xlabel("Predicción", labelpad=8)
            ax.set_ylabel("Referencia real", labelpad=8)
            ax.set_title(f"Gemma 4 estándar, $K={row['k']}$", pad=14)
            ax.tick_params(length=0)
            for i in range(2):
                for j in range(2):
                    value = f"{percentages[i, j]:.1f}".replace(".", ",")
                    ax.text(
                        j,
                        i,
                        value + " %",
                        ha="center",
                        va="center",
                        fontsize=20,
                        color="white" if percentages[i, j] > 55 else "#252C2D",
                    )
            sensitivity = f"{float(row['sensitivity_mean']) * 100:.1f}".replace(".", ",")
            ax.text(
                0.5,
                -0.28,
                f"Sensibilidad (recall): {sensitivity} %",
                transform=ax.transAxes,
                ha="center",
                fontsize=12,
            )
        fig.subplots_adjust(left=0.09, right=0.98, top=0.84, bottom=0.27, wspace=0.55)
        fig.savefig(destination / matrix_name)
        plt.close(fig)

    provenance = {
        "model": MODEL,
        "condition": "estandar",
        "sources": {
            key: {
                "path": snapshot["source"] + "/" + sources[key]["path"],
                "sha256": sources[key]["sha256"],
                "rows": series[key],
            }
            for key in series
        },
        "figures": {
            curve_name: {"series": ["vlm_sim", "vlm_transfer"]},
            matrix_name: {
                "source": "vlm_transfer",
                "k": [4, 32],
                "normalization": "Percent within each reference class, using pooled counts",
                "repeated_cohort": "Three evaluations of the same 317 patients, not 951 patients",
            },
        },
    }
    for name, item in provenance["figures"].items():
        item["sha256"] = hashlib.sha256((destination / name).read_bytes()).hexdigest()
    return provenance
