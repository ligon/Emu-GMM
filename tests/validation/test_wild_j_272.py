"""Checks for the scalar CU experiment, independent of the reported rates."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from emu_gmm import j_test
from emu_gmm.inference import moment_wild_bootstrap

from scripts.validation import wild_j_272 as study


def test_periodic_search_compares_distinct_minima():
    def loss(t):
        return jnp.sin(t - 0.4) ** 2 + 0.1 * jnp.cos(t - 0.4)

    t, count, resolved = study._minimum(loss, 2 * np.pi, 64)
    assert resolved and count == 2
    assert float(loss(t)) == pytest.approx(-0.1)
    _, count, resolved = study._minimum(lambda t: t, None, 64)
    assert not resolved and count == 0


@pytest.mark.parametrize("design", ["circle", "rotation", "mean"])
def test_corrected_observation_and_change_of_units(design):
    n = 20 if design == "mean" else 32
    result = jax.jit(lambda rep: study.evaluate(design, n, rep, 1.0, 0, 99))(7)
    assert result["valid"]
    assert float(result["K"]) < 1e-10
    assert float(result["J_corrected"]) == pytest.approx(float(result["J_raw"]))
    if design != "rotation":
        assert float(result["p_current"]) == float(result["p_corrected"])

    # Independently scale every contribution and recompute V and the
    # derivative. This tests the shortcut used for the units control.
    seed = 20260702 if design == "mean" else study.SEED
    key = jax.random.fold_in(jax.random.PRNGKey(seed), 7)
    measure, cov, model, _ = study._experiment(
        design, n, jax.random.fold_in(key, 1), 1.0, 0
    )

    def scaled(x, theta):
        return jnp.exp(jnp.sin(2 * theta.t)) * model(x, theta)

    theta = study.Parameter(result["t"])
    check = j_test(measure, cov, scaled, theta, regularization=study._NoRidge())
    assert float(check.J_stat) == pytest.approx(float(result["J_raw"]))
    boot = moment_wild_bootstrap(
        scaled,
        theta,
        measure,
        cov,
        n_boot=99,
        V=check.V_X,
        key=jax.random.fold_in(key, 2),
    )
    assert float(boot.J_observed) == pytest.approx(float(result["J_rescaled"]))
    assert float(boot.p_value) == pytest.approx(float(result["p_rescaled"]))
    assert float(boot.J_boot.mean()) == pytest.approx(float(result["mean_rescaled"]))


def test_projected_limits_at_zero_signal():
    from scipy.stats import chi2

    from scripts.validation.summarize_wild_j_272 import projected_limit

    q = chi2.isf(0.05, 4)
    # The circle collapses to a point. For the two central Gaussian
    # columns the smaller eigenvalue has a polynomial-exponential tail.
    assert projected_limit("circle", 0.0) == pytest.approx(chi2.sf(q, 5), abs=1e-10)
    central = np.exp(-q) * (1 + q + q**2 / 6)
    assert projected_limit("rotation", 0.0) == pytest.approx(central, abs=1e-10)
    assert projected_limit("circle", 0.1) > 0.05 > projected_limit("rotation", 0.1)
