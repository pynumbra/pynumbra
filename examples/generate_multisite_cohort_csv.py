# SPDX-License-Identifier: Apache-2.0
"""Generate a deterministic synthetic multi-site cohort CSV for Studio Track A/B exploration.

The generated dataset contains strictly synthetic, pseudonymized records with no patient
data or protected health information (PHI). It exercises PyNumbra Studio's ``Inspect CSV``
5-row schema preview, Track A cohort integrity auditing, and Track B multi-site survival,
Vickers survival DCA, and leave-site-out (LSO) recalibration workflows.

Example
-------
.. code-block:: sh

    uv run python examples/generate_multisite_cohort_csv.py --out /tmp/multisite_cohort.csv
    uv run pynumbra studio --cohort-csv /tmp/multisite_cohort.csv \
        --patient-col patient_id --site-col site --subgroup-col stage \
        --time-col os_months --event-col os_event --label-col label \
        --score-col score --time-unit months --survival-horizon 24
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

__all__ = ["generate_multisite_cohort_csv"]


def generate_multisite_cohort_csv(
    output_path: str | Path,
    *,
    n_samples: int = 120,
    seed: int = 42,
) -> Path:
    """Write a deterministic synthetic multi-site survival/classification cohort CSV.

    Parameters
    ----------
    output_path : str | pathlib.Path
        Destination path for the generated CSV file.
    n_samples : int, optional
        Total number of synthetic cohort rows (default: ``120``).
    seed : int, optional
        Random generator seed for deterministic output (default: ``42``).

    Returns
    -------
    pathlib.Path
        Resolved path to the written CSV file.
    """
    rng = np.random.default_rng(seed)
    out = Path(output_path).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)

    sites = ("site_a", "site_b", "site_c")
    site_shifts = {"site_a": 0.0, "site_b": 0.35, "site_c": -0.25}
    stages = ("I", "II", "III")

    headers = [
        "patient_id",
        "site",
        "stage",
        "os_months",
        "os_event",
        "label",
        "score",
        "age_years",
        "tumor_volume_cc",
    ]

    with out.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(headers)
        for idx in range(n_samples):
            patient_id = f"PAT_{idx:04d}"
            site = sites[idx % len(sites)]
            stage = stages[int(rng.integers(0, len(stages)))]
            stage_risk = {"I": -0.6, "II": 0.0, "III": 0.7}[stage]

            latent_risk = float(stage_risk + site_shifts[site] + rng.normal(0.0, 0.7))
            prob = float(1.0 / (1.0 + np.exp(-latent_risk)))
            label = int(rng.random() < prob)

            rate = 0.025 * float(np.exp(0.65 * latent_risk))
            event_time = float(rng.exponential(1.0 / max(rate, 1e-4)))
            censor_time = float(rng.uniform(10.0, 60.0))
            os_months = round(min(event_time, censor_time), 2)
            os_event = int(event_time <= censor_time)

            age_offset = 2.5 if site == "site_b" else 0.0
            age_years = round(float(62.0 + rng.normal(0.0, 9.0) + age_offset), 1)
            if idx % 17 == 0:
                tumor_volume_str = ""
            else:
                tumor_volume_str = f"{max(1.0, float(rng.lognormal(2.2, 0.5))):.2f}"

            writer.writerow(
                [
                    patient_id,
                    site,
                    stage,
                    f"{os_months:.2f}",
                    os_event,
                    label,
                    f"{np.clip(prob, 0.01, 0.99):.4f}",
                    f"{age_years:.1f}",
                    tumor_volume_str,
                ]
            )

    return out


def _main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate a synthetic multi-site CSV cohort for PyNumbra Studio."
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("multisite_cohort_synthetic.csv"),
        help="Output CSV file path (default: ./multisite_cohort_synthetic.csv).",
    )
    parser.add_argument(
        "--n-samples",
        type=int,
        default=120,
        help="Number of synthetic rows to generate (default: 120).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic NumPy seed (default: 42).",
    )
    args = parser.parse_args()
    dest = generate_multisite_cohort_csv(args.out, n_samples=args.n_samples, seed=args.seed)
    print(f"Wrote {args.n_samples} synthetic rows to {dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
