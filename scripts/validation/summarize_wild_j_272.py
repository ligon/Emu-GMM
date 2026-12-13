"""Summarize the pre-specified fitted J experiment. Run as a module."""

import argparse
import csv
import math
from functools import cache
from itertools import pairwise
from pathlib import Path

import numpy as np
from scipy.integrate import quad
from scipy.stats import chi2, ncx2

from scripts.validation.random_stratum_bootstrap_251 import finite_summary, rate_record
from scripts.validation.wild_j_272 import ARMS, SEED, M

ALPHA = 0.05


@cache
def projected_limit(design, k):
    """Infinite-sign null limit at fixed k for the two five-moment designs."""
    q = chi2.isf(ALPHA, M - 1)
    if design == "circle":

        def integrand(s):
            radial = (math.sqrt(s) - k) ** 2
            return ncx2.pdf(s, 2, k * k) * chi2.sf(q - radial, M - 2)

        points = [0.0, (k + math.sqrt(q)) ** 2, math.inf]
        if k > math.sqrt(q):
            points.insert(1, (k - math.sqrt(q)) ** 2)
    elif design == "rotation" and M == 5:

        def integrand(s):
            r = math.sqrt(1 - q / s)
            tail = math.exp(-q / 2) * r * (1 + q / 2 + q / (2 * s))
            return ncx2.pdf(s, M, k * k) * tail

        points = [q, math.inf]
    else:
        raise ValueError(design)
    return sum(quad(integrand, a, b, epsabs=1e-11)[0] for a, b in pairwise(points))


def load_cell(base, design, n, k, h, grid, reps):
    name = base / f"{design}-{n}-{k:.8g}-{h}.npz"
    with np.load(name) as f:
        cell = dict(f)
    seed = 20260702 if design == "mean" else SEED
    expected = dict(design=design, n=n, k=k, h=h, grid=grid, draws=999, seed=seed)
    if any(cell[key] != value for key, value in expected.items()) or cell[
        "valid"
    ].shape != (reps,):
        raise ValueError(f"Unexpected cell metadata or sample count in {name}")
    return cell


def summarize(base, design, n, k, h):
    control = design == "mean"
    reps = 500 if control else 5000
    cell = load_cell(base / "results", design, n, k, h, 64, reps)
    valid = cell["valid"]
    count = int(valid.sum())
    if not count:
        raise ValueError(f"No usable replications for {design} {n} {k} {h}")
    limit = None
    if not control and h == 0:
        limit = ALPHA if k == math.sqrt(n) else projected_limit(design, k)
    row = dict(
        design=design, n=n, k=k, h=h, reps=reps, valid=count, corrected_limit=limit
    )
    for key in ("resolved", "rank_ok", "finite", "match"):
        row["failed_" + key] = int((~cell[key]).sum())
    row.update(
        multiple=int((cell["minima"] > 1).sum()),
        max_gap=cell["gap"][valid].max(),
        max_K=cell["K"][valid].max(),
        fine_valid=None,
        fine_max_J_change=None,
        fine_max_p_change=None,
    )
    if not control:
        fine = load_cell(base / "fine", design, n, k, h, 256, 100)
        both = fine["valid"] & valid[:100]
        row["fine_valid"] = int(both.sum())
        for field in ("J", "p"):
            row[f"fine_max_{field}_change"] = max(
                np.abs(fine[key] - cell[key][:100])[both].max()
                for key in (f"{field}_{arm}" for arm in ARMS)
            )

    reject = {}
    for arm in ARMS:
        reject[arm] = (cell["p_" + arm][valid] <= ALPHA).astype(int)
        rate = rate_record(int(reject[arm].sum()), count)
        row[arm + "_rejections"] = rate["numerator"]
        row[arm] = rate["rate"]
        row[arm + "_mcse"] = rate["mcse"]
        row[arm + "_lo"], row[arm + "_hi"] = rate["wilson95"]
        row[arm + "_observed"] = cell["J_" + arm][valid].mean()
        row[arm + "_reference"] = cell["mean_" + arm][valid].mean()
    for arm in ("current", "raw", "rescaled"):
        diff = reject["corrected"] - reject[arm]
        paired = finite_summary(diff)
        row["disagree_" + arm] = int(np.count_nonzero(diff))
        row["delta_" + arm] = paired["mean"]
        row["delta_" + arm + "_mcse"] = paired["mean_mcse"]
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path, help="parent of results/ and fine/")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = [
        summarize(args.base, design, n, k, h)
        for design in ("circle", "rotation")
        for n in (80, 320)
        for k in (0.1, 1.0, 4.0, math.sqrt(n))
        for h in (0, 3)
    ]
    rows.append(summarize(args.base, "mean", 20, 1.0, 0))
    with args.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
