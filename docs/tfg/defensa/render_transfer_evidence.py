#!/usr/bin/env python3
"""Rebuild the defense transfer figures from the included aggregate snapshot."""

import json
from pathlib import Path

from ecg_few.reporting.defense import render_transfer_evidence

if __name__ == "__main__":
    directory = Path(__file__).resolve().parent
    provenance = render_transfer_evidence(
        directory / "data/results_snapshot.json", directory / "assets"
    )
    (directory / "data/transfer_evidence.json").write_text(
        json.dumps(provenance, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
