r"""The ``estimate(linear=True)`` affine one-step fast path.

``linear=True`` asserts the whitened moment is affine in :math:`\theta`, so the
least-squares minimiser is reached in a single exact Gauss--Newton step and the
iterative optimiser is skipped (the resolved optimiser is wrapped in
``linear_solver(verify=False)``). These tests pin:

1. **Correctness** --- on a linear over-identified IV fit under a
   :math:`\theta`-independent weight, ``linear=True`` reproduces the iterative
   optimiser's point *and* standard errors to machine precision, and the
   optimiser info reports the one-step ``backend == "linear"`` (``steps == 1``).
2. **The guards** --- ``linear=True`` refuses the two detectable ways its
   affine assertion cannot hold: a manifold parameter (``TypeError``) and
   ``ContinuouslyUpdated`` weighting (``ValueError``).
3. **No double-wrap** --- ``linear=True`` alongside an explicit
   ``optimizer=linear_solver(...)`` uses that solver as-is.
4. **Unverified solver under CUE** (#271) --- an explicit
   ``linear_solver(verify=False)`` is refused with ``ContinuouslyUpdated``
   weighting on every route, since its one step is not a CUE solution and
   would be reported as converged.
"""

from __future__ import annotations

import jax.numpy as jnp
import jax_dataclasses as jdc
import numpy as np
import pytest
from emu_gmm import (
    AnalyticalCovariance,
    AnalyticalMeasure,
    ContinuouslyUpdated,
    EmpiricalMeasure,
    Fixed,
    Identity,
    IIDCovariance,
    IteratedWeighting,
    ManifoldLeaf,
    Positive,
    build_estimator,
    estimate,
    linear_solver,
    optimistix_lm,
    riemannian_lm,
    riemannian_tr,
    scipy_lm,
)


@jdc.pytree_dataclass
class _P:
    b0: float
    b1: float


def _iv_resid(row, th):
    # Instruments (1, z1, z2, z3) times the structural residual -> M=4 moments,
    # affine in (b0, b1).
    Zr = jnp.array([1.0, row[2], row[3], row[4]])
    return Zr * (row[0] - th.b0 - th.b1 * row[1])


@pytest.fixture(scope="module")
def iv_data():
    rng = np.random.default_rng(20260705)
    n = 400
    z = rng.normal(size=(n, 3))
    xe = z @ np.array([1.0, 0.5, -0.5]) + rng.normal(size=n)
    y = 1.0 + 2.0 * xe + rng.normal(size=n)
    X = np.column_stack([y, xe, z])  # cols: y, xe, z1, z2, z3
    n_ = X.shape[0]
    Z = np.column_stack([np.ones(n_), z])
    V0 = jnp.asarray(Z.T @ Z / n_)  # the 2SLS fixed weight (Z'Z/n)
    return jnp.asarray(X), V0


def _fit(X, *, weighting, linear=False, optimizer=None):
    return estimate(
        _iv_resid,
        EmpiricalMeasure.from_arrays(X, M=4),
        covariance=IIDCovariance(),
        weighting=weighting,
        optimizer=optimizer,
        linear=linear,
        theta_init=_P(b0=0.0, b1=0.0),
    )


class TestCorrectness:
    def test_matches_iterative_point_and_se_to_machine_precision(self, iv_data):
        """linear=True == the iterative optimiser (same fixed weight), ~1e-10."""
        X, V0 = iv_data
        r_lin = _fit(X, weighting=Fixed(V0=V0), linear=True)
        r_it = _fit(X, weighting=Fixed(V0=V0), optimizer=optimistix_lm())
        np.testing.assert_allclose(
            float(r_lin.theta_hat.b0), float(r_it.theta_hat.b0), rtol=0, atol=1e-9
        )
        np.testing.assert_allclose(
            float(r_lin.theta_hat.b1), float(r_it.theta_hat.b1), rtol=0, atol=1e-9
        )
        # Inference is untouched by the solver swap: SEs coincide.
        se_lin = np.asarray(r_lin.asymptotic().se())
        se_it = np.asarray(r_it.asymptotic().se())
        np.testing.assert_allclose(se_lin, se_it, rtol=1e-8, atol=1e-10)

    def test_reports_one_step_linear_backend(self, iv_data):
        """The fast path actually fired: backend 'linear', a single step."""
        X, V0 = iv_data
        info = _fit(X, weighting=Fixed(V0=V0), linear=True).diagnostics.optimizer_info
        assert info.backend == "linear"
        assert int(info.steps) == 1

    def test_identity_weight_also_one_step(self, iv_data):
        """An Identity (unweighted) over-identified fit is affine too -> one step."""
        X, _ = iv_data
        r_lin = _fit(X, weighting=Identity(), linear=True)
        r_it = _fit(X, weighting=Identity(), optimizer=optimistix_lm())
        assert r_lin.diagnostics.optimizer_info.backend == "linear"
        np.testing.assert_allclose(
            float(r_lin.theta_hat.b1), float(r_it.theta_hat.b1), rtol=0, atol=1e-9
        )

    def test_iterated_weighting_inner_solves_are_linear(self, iv_data):
        """IteratedWeighting holds W fixed within each inner solve -> affine there."""
        X, _ = iv_data
        r_lin = _fit(X, weighting=IteratedWeighting(), linear=True)
        r_it = _fit(X, weighting=IteratedWeighting(), optimizer=scipy_lm())
        assert r_lin.converged and r_it.converged
        np.testing.assert_allclose(
            float(r_lin.theta_hat.b1), float(r_it.theta_hat.b1), rtol=0, atol=1e-8
        )


class TestGuards:
    def test_continuously_updated_weighting_refused(self, iv_data):
        """CU makes even a linear moment a nonlinear program -> ValueError."""
        X, _ = iv_data
        with pytest.raises(ValueError, match="ContinuouslyUpdated") as excinfo:
            _fit(X, weighting=ContinuouslyUpdated(), linear=True)
        assert "Fixed(V0=V0)" in str(excinfo.value)

    def test_default_weighting_is_cu_and_refused(self, iv_data):
        """The default weighting is CU, so bare linear=True refuses (steers to Fixed)."""
        X, _ = iv_data
        with pytest.raises(ValueError, match="theta-independent weight"):
            estimate(
                _iv_resid,
                EmpiricalMeasure.from_arrays(X, M=4),
                covariance=IIDCovariance(),
                linear=True,
                theta_init=_P(b0=0.0, b1=0.0),
            )

    def test_manifold_parameter_refused(self, iv_data):
        """A curved / gauge leaf has no one-step lstsq solution -> TypeError."""
        X, V0 = iv_data

        @jdc.pytree_dataclass
        class _PM:
            b0: float
            s: ManifoldLeaf

        def _resid(row, th):
            return jnp.array([row[0] - th.b0, th.s.array * row[2], row[3], row[4]])

        with pytest.raises(TypeError, match="Euclidean"):
            estimate(
                _resid,
                EmpiricalMeasure.from_arrays(X, M=4),
                covariance=IIDCovariance(),
                weighting=Fixed(V0=V0),
                linear=True,
                theta_init=_PM(b0=0.0, s=ManifoldLeaf(jnp.array(1.0), Positive())),
            )

    @pytest.mark.parametrize("riemannian", [riemannian_lm, riemannian_tr])
    def test_riemannian_optimizer_on_euclidean_leaves_names_the_optimizer(
        self, iv_data, riemannian
    ):
        """#269: the parameters are Euclidean, so the refusal must not blame them."""
        X, V0 = iv_data
        with pytest.raises(TypeError, match="RiemannianOptimizer") as excinfo:
            _fit(X, weighting=Fixed(V0=V0), linear=True, optimizer=riemannian())
        assert "supports only Euclidean parameters" not in str(excinfo.value)


class TestUnverifiedSolverUnderCUE:
    """#271: one unverified step does not solve the CUE, so refuse the pairing."""

    @pytest.mark.parametrize("linear", [False, True])
    @pytest.mark.parametrize("weighting", [None, ContinuouslyUpdated()])
    def test_estimate_refuses(self, iv_data, weighting, linear):
        """Default and explicit CUE, with and without ``linear=True``."""
        X, _ = iv_data
        with pytest.raises(
            ValueError, match="verify=False.*ContinuouslyUpdated"
        ) as excinfo:
            _fit(
                X,
                weighting=weighting,
                linear=linear,
                optimizer=linear_solver(verify=False),
            )
        assert "Fixed(V0=V0)" in str(excinfo.value)

    def test_build_estimator_refuses_at_construction(self, iv_data):
        X, _ = iv_data
        with pytest.raises(ValueError, match="verify=False.*ContinuouslyUpdated"):
            build_estimator(
                _iv_resid,
                measure=EmpiricalMeasure.from_arrays(X, M=4),
                covariance=IIDCovariance(),
                optimizer=linear_solver(verify=False),
                theta_init=_P(b0=0.0, b1=0.0),
            )

    def test_just_identified_refused(self, iv_data):
        """M == K does not rescue it: the whitening still depends on theta."""
        X, _ = iv_data

        def _resid(row, th):
            return jnp.array([1.0, row[2]]) * (row[0] - th.b0 - th.b1 * row[1])

        with pytest.raises(ValueError, match="verify=False.*ContinuouslyUpdated"):
            estimate(
                _resid,
                EmpiricalMeasure.from_arrays(X, M=2),
                covariance=IIDCovariance(),
                optimizer=linear_solver(verify=False),
                theta_init=_P(b0=0.0, b1=0.0),
            )

    def test_unverified_fallback_refused(self, iv_data):
        """The certificate fails under CUE, so the fallback is what would run."""
        X, _ = iv_data
        with pytest.raises(ValueError, match="verify=False.*ContinuouslyUpdated"):
            _fit(
                X,
                weighting=ContinuouslyUpdated(),
                optimizer=linear_solver(fallback=linear_solver(verify=False)),
            )

    @pytest.mark.parametrize("linear", [False, True])
    def test_verified_solver_still_allowed_and_correct(self, iv_data, linear):
        """verify=True is safe here: the certificate fails and the fallback runs."""
        X, _ = iv_data
        r = _fit(
            X,
            weighting=ContinuouslyUpdated(),
            linear=linear,
            optimizer=linear_solver(),
        )
        r_it = _fit(X, weighting=ContinuouslyUpdated(), optimizer=optimistix_lm())
        assert r.converged
        assert r.diagnostics.optimizer_info.backend == "optimistix"
        np.testing.assert_allclose(
            float(r.theta_hat.b1), float(r_it.theta_hat.b1), rtol=0, atol=1e-8
        )

    def test_constant_V_is_refused_unverified_and_certified_verified(self):
        """With V free of theta the CUE residual IS affine. The framework cannot
        tell, so it still refuses the unverified step; ``verify=True`` certifies
        that same step and takes it, so nothing is lost."""
        kw = dict(
            covariance=AnalyticalCovariance(
                covariance_fn=lambda model, theta: jnp.diag(jnp.array([1.0, 2.0, 4.0]))
            ),
            weighting=ContinuouslyUpdated(),
            theta_init=_P(b0=0.0, b1=0.0),
        )
        measure = AnalyticalMeasure(
            expectation_fn=lambda model, theta: model(None, theta)
        )

        def _resid(row, th):
            return jnp.array([th.b0 - 1.0, th.b1 - 2.0, th.b0 + th.b1 - 2.5])

        with pytest.raises(ValueError, match="verify=False.*ContinuouslyUpdated"):
            estimate(_resid, measure, optimizer=linear_solver(verify=False), **kw)
        r = estimate(_resid, measure, optimizer=linear_solver(), **kw)
        info = r.diagnostics.optimizer_info
        assert info.backend == "linear" and int(info.steps) == 1
        assert float(r.diagnostics.final_gradient_norm) < 1e-8

    @pytest.mark.parametrize("linear", [False, True])
    @pytest.mark.parametrize("kind", ["fixed", "identity", "iterated"])
    def test_theta_independent_weights_unaffected(self, iv_data, kind, linear):
        """The exact cases stay accepted, and really are stationary."""
        X, V0 = iv_data
        weighting = {
            "fixed": Fixed(V0=V0),
            "identity": Identity(),
            "iterated": IteratedWeighting(),
        }[kind]
        r = _fit(
            X,
            weighting=weighting,
            linear=linear,
            optimizer=linear_solver(verify=False),
        )
        reference = scipy_lm() if kind == "iterated" else optimistix_lm()
        r_it = _fit(X, weighting=weighting, optimizer=reference)
        assert r.converged and r_it.converged
        np.testing.assert_allclose(
            float(r.theta_hat.b1), float(r_it.theta_hat.b1), rtol=0, atol=1e-8
        )
        if kind != "iterated":
            # One exact step: the gradient vanishes although, being
            # over-identified, the objective does not.
            assert float(r.diagnostics.final_gradient_norm) < 1e-8
            assert float(r.objective_value) > 1e-6


class TestNoDoubleWrap:
    def test_explicit_linear_solver_used_as_is(self, iv_data):
        """linear=True with an explicit linear_solver(...) doesn't re-wrap it."""
        X, V0 = iv_data
        # verify=True solver: certifies then would delegate; on this affine fit
        # the certificate holds, so it still lands on the one-step solution.
        r = _fit(
            X,
            weighting=Fixed(V0=V0),
            linear=True,
            optimizer=linear_solver(fallback=optimistix_lm(), verify=True),
        )
        r_it = _fit(X, weighting=Fixed(V0=V0), optimizer=optimistix_lm())
        np.testing.assert_allclose(
            float(r.theta_hat.b1), float(r_it.theta_hat.b1), rtol=0, atol=1e-9
        )
