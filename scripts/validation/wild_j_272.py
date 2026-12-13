"""Fitted CU wild J experiment for issue 272. See docs/validation/wild-j-272.org.

The scalar search is specific to these experiments. All criterion evaluations,
derivative corrections and sign tests use package code.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import jax
import jax.numpy as jnp
import jax_dataclasses as jdc
import numpy as np
from emu_gmm import ClusteredCovariance, EmpiricalMeasure, j_test, k_statistic
from emu_gmm.inference import moment_wild_bootstrap
from emu_gmm.inference.k_statistic import _compute_d_tilde

M = 5
SEED = 2722026
ARMS = ("current", "raw", "corrected", "rescaled", "fixed")


@jdc.pytree_dataclass
class Parameter:
    t: float


class _NoRidge:
    """Use the uncentered scatter throughout, including during the search."""

    def apply(self, V):
        return V, jnp.asarray(0.0)


class _ProjectionMeasure:
    """Supply just the projector column to the existing sign experiment."""

    def __init__(self, measure, column):
        self.measure = measure
        self.column = column

    def __getattr__(self, name):
        return getattr(self.measure, name)

    def jacobian(self, model, theta):
        return self.column


def _minimum(objective, period, grid):
    """Bracket each sampled -/+ crossing on the circle, refine and compare.

    The common-mean control has a unique minimum on the real line. For
    that control check a single wide bracket instead of wrapping around.
    """
    points = (
        jnp.array([-5.0, 7.0])
        if period is None
        else jnp.linspace(-period / 2, period / 2, grid + 1)
    )

    def slope(t):
        return jax.jvp(objective, (t,), (jnp.ones_like(t),))[1]

    values, deriv = jax.vmap(lambda t: (objective(t), slope(t)))(points)
    crossings = (deriv[:-1] <= 0) & (deriv[1:] > 0)
    starts = jnp.nonzero(crossings, size=points.size - 1)[0]

    def refine(i, state):
        best, arg = state
        left = starts[i]

        def bisect(_, bounds):
            lo, hi = bounds
            mid = (lo + hi) / 2
            rising = slope(mid) > 0
            return jnp.where(rising, lo, mid), jnp.where(rising, mid, hi)

        a, b = jax.lax.fori_loop(0, 40, bisect, (points[left], points[left + 1]))
        t = (a + b) / 2
        q = objective(t)
        return jnp.minimum(best, q), jnp.where(q < best, t, arg)

    count = crossings.sum()
    q, t = jax.lax.fori_loop(0, count, refine, (jnp.inf, 0.0))
    resolved = (
        (count > 0)
        & jnp.isfinite(deriv).all()
        & jnp.isfinite(values).all()
        & (q <= values.min() + 1e-9)
        & (jnp.abs(slope(t)) < 1e-7)
    )
    return t, count, resolved


def _experiment(design, n, key, k, h):
    """The historical control retains the row ordering and keys of #184."""
    if design == "mean":
        x = 1.0 + jax.random.normal(key, (200, M), dtype=jnp.float64)
        ids = jnp.repeat(jnp.arange(20), 10)

        def model(row, theta):
            return row - theta.t

        period = None
    else:
        x = jax.random.normal(key, (n, 2 * M), dtype=jnp.float64)
        x = x.at[:, 2].add(h / jnp.sqrt(n))
        ids = jnp.arange(n)
        signal = k / jnp.sqrt(n)
        if design == "circle":

            def model(row, theta):
                shift = jnp.array([jnp.sin(theta.t), 1 - jnp.cos(theta.t)])
                return row[:M].at[:2].add(signal * shift)

            period = 2 * jnp.pi
        elif design == "rotation":
            x = x.at[:, M].add(signal)

            def model(row, theta):
                return row[:M] * jnp.cos(theta.t) + row[M:] * jnp.sin(theta.t)

            period = jnp.pi
        else:
            raise ValueError(design)
    measure = EmpiricalMeasure(
        x=x, mask=jnp.ones((x.shape[0], M)), weights=jnp.ones(x.shape[0])
    )
    covariance = ClusteredCovariance(cluster_ids=ids, n_clusters=n)
    return measure, covariance, model, period


def evaluate(design, n, rep, k, h, draws=999, grid=64):
    """One paired experiment. Return diagnostic events as well as p-values."""
    key = jax.random.fold_in(
        jax.random.PRNGKey(20260702 if design == "mean" else SEED), rep
    )
    data_key = jax.random.fold_in(key, 1)
    sign_key = jax.random.fold_in(key, 2)
    measure, cov, model, period = _experiment(design, n, data_key, k, h)

    def criterion(t):
        return j_test(measure, cov, model, Parameter(t), regularization=_NoRidge())

    t, minima, resolved = _minimum(lambda a: criterion(a).J_stat, period, grid)
    theta = Parameter(t)
    fitted = criterion(t)
    V = fitted.V_X.array
    m = measure.expectation(model, theta)
    G = measure.jacobian(model, theta)
    D = _compute_d_tilde(
        measure, cov, model, theta, m=m, G=G, V_star=V, score_cov_fn=None
    )
    ks = k_statistic(theta, measure, cov, model, V=V)
    # At the fitted point, changing units by exp(sin(2t)) multiplies
    # every contribution and L by the same positive scalar. Only this
    # additive term in the whitened raw derivative survives.
    changed = G + 2 * jnp.cos(2 * t) * m[:, None]

    def test(data, at=theta, weight=V, project=True, rng=sign_key):
        return moment_wild_bootstrap(
            model,
            at,
            data,
            cov,
            n_boot=draws,
            key=rng,
            V=weight,
            project_estimation_effect=project,
        )

    true_t = 1.0 if design == "mean" else 0.0
    tests = (
        test(measure),
        test(measure, project=False),
        test(_ProjectionMeasure(measure, D)),
        test(_ProjectionMeasure(measure, changed)),
        test(
            measure,
            Parameter(true_t),
            criterion(true_t).V_X.array,
            False,
            jax.random.fold_in(key, 3),
        ),
    )
    out = {"t": t, "minima": minima, "resolved": resolved, "K": ks.K}
    finite = jnp.isfinite(ks.S) & jnp.isfinite(ks.K)
    for name, result in zip(ARMS, tests, strict=True):
        out["p_" + name] = result.p_value
        out["J_" + name] = result.J_observed
        out["mean_" + name] = result.J_boot.mean()
        finite &= jnp.isfinite(result.p_value) & jnp.isfinite(result.J_boot).all()
    out["finite"] = finite
    out["rank_ok"] = (
        jnp.min(jnp.stack([jnp.linalg.norm(col) for col in (G, D, changed)])) > 1e-12
    )
    out["gap"] = jnp.abs(fitted.J_stat - tests[2].J_observed)
    out["match"] = jnp.abs(ks.S - tests[2].J_observed) < 1e-8
    out["valid"] = (
        resolved & finite & out["rank_ok"] & out["match"] & (out["gap"] < 1e-8)
    )
    return out


def run(design, n, k, reps, draws, grid, batch, output):
    sample = jax.jit(
        jax.vmap(
            lambda rep, h: evaluate(design, n, rep, k, h, draws, grid),
            in_axes=(0, None),
        )
    )
    for h in (0,) if design == "mean" else (0, 3):
        blocks = []
        for start in range(0, reps, batch):
            blocks.append(jax.device_get(sample(jnp.arange(start, start + batch), h)))
        rows = {
            name: np.concatenate([b[name] for b in blocks])[:reps] for name in blocks[0]
        }
        path = output / f"{design}-{n}-{k:.8g}-{h}.npz"
        np.savez_compressed(
            path,
            design=design,
            n=n,
            k=k,
            h=h,
            draws=draws,
            grid=grid,
            seed=20260702 if design == "mean" else SEED,
            **rows,
        )
        print(path, int(rows["valid"].sum()), "valid of", reps, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("design", choices=("circle", "rotation", "mean"))
    parser.add_argument("--n", type=int, default=80)
    parser.add_argument("--signal", default="1", help="root-n signal or strong")
    parser.add_argument("--reps", type=int, default=5000)
    parser.add_argument("--draws", type=int, default=999)
    parser.add_argument("--grid", type=int, default=64)
    parser.add_argument("--batch", type=int, default=10)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    n = 20 if args.design == "mean" else args.n
    k = np.sqrt(n) if args.signal == "strong" else float(args.signal)
    if (
        min(args.batch, args.draws, args.reps) < 1
        or n <= M
        or args.grid < 8
        or not 0 < k < np.inf
    ):
        parser.error("require positive counts and finite signal, n > M, grid >= 8")
    args.output.mkdir(parents=True, exist_ok=True)
    run(args.design, n, k, args.reps, args.draws, args.grid, args.batch, args.output)


if __name__ == "__main__":
    main()
