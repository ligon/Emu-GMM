"""The :func:`estimate` entry point and the :func:`build_estimator` factory.

Ties Phases 1-4 together into a stateless function:

1. Build a :class:`LabelContext` from the user's parameter dataclass and
   --- if the structural model returns a labelled vector --- from the
   model's output. The context lives as a static closure variable; it
   does not enter the traced inputs of any jit'd function.
2. Flatten ``theta_init`` to a 1-D JAX array via
   :func:`emu_gmm._internal.params.flatten_params`.
3. Construct the residual function ``y(theta_flat)`` by routing through
   ``measure.expectation`` -> ``covariance.covariance`` ->
   ``regularization.apply`` -> ``weighting.whitening_residual``. Hand it
   to the :class:`Optimizer`.
4. At the optimum, compute :math:`G(\\hat\\theta)`,
   :math:`\\Sigma_{\\hat\\theta}`, the J statistic, and a labelled
   :class:`Diagnostics` record. Wrap everything into an
   :class:`EstimationResult` and return.

The :func:`build_estimator` factory exposes the setup-once /
call-many pattern: it does the one-time work (label probing, anchored-
ridge construction, jit compilation of the post-optimum inference
block, residual-closure construction) and returns a callable
``f(theta_init, measure) -> EstimationResult`` that pays the compile
cost only on the *first* call. :func:`estimate` is now a thin wrapper
around :func:`build_estimator`; its result is bitwise-equivalent to
the v1 path for one-shot callers.

Caching contract (#124)
-----------------------
On the ported surface (v1 scalar parameters, or native LM/TR with a built-in
measure, and an optimiser exposing the ``args`` channel),
the measure rides through the jit boundary as a TRACED ARGUMENT of a
factory-built kernel: any call-time measure of the template's class
shares one trace per shape signature, so fresh same-structure measures
(the repeated-estimation case) cost no retrace at all. This is the
design.org Section 5 pytree-composability story applied to the output
side of the factory; measured at ~240x on the per-replicate path
(issue #124, spike report).

Outer-loop weightings (IteratedWeighting and any third-party strategy
whose ``outer_loop_driver`` accepts the ``fixed_kernel=`` capability)
ride the args channel too (PR B): the inner Fixed-weight solves thread
``args=(measure, L0_k)`` through one factory-stable kernel, so all
outer steps and repeated fits share a single trace, and the
post-optimum inference reuses the traced kernel. Native manifold outer solves
also retain their pytree geometry and gauge-invariant stopping. The remaining
branches (third-party v2 optimisers/measures, third-party
two-argument optimisers, old-signature outer-loop drivers) ride the
legacy closure contract: the residual closure captures the *template*
measure instance; same-object calls reuse the optimiser's compilation
cache, while a different measure object rebuilds the closure and the
optimiser path traces once more (its internal cache keys on closure
identity).

See ``docs/api-sketch.org`` Section 4 and
``docs/implementation-plan.org`` Section 7 for the architectural spec.
"""

from __future__ import annotations

import dataclasses
import inspect
from collections.abc import Callable
from typing import Any, cast

import jax
import jax.numpy as jnp
import jax.scipy.linalg
import jax.scipy.stats
import numpy as np
from jaxtyping import Array, Float

from emu_gmm._internal import axes as axes_mod
from emu_gmm._internal import cholesky as cho
from emu_gmm._internal import labels as labels_mod
from emu_gmm._internal import params as params_mod
from emu_gmm._internal.jacobian import columnwise_jacobian
from emu_gmm._internal.models import prepare_row_model
from emu_gmm._internal.pinv_eigvalrule import pinv_eigvalrule
from emu_gmm.diagnostics import (
    build_diagnostics,
    build_optimizer_health,
    compute_cond_info,
    regularization_adjusted_pvalue,
)
from emu_gmm.manifolds.euclidean import Euclidean
from emu_gmm.manifolds.optimizer import RiemannianOptimizer
from emu_gmm.manifolds.riemannian_lm import _RiemannianLM, riemannian_lm
from emu_gmm.manifolds.riemannian_tr import _RiemannianTR
from emu_gmm.manifolds.spec import ManifoldSpec
from emu_gmm.measures.analytical import AnalyticalMeasure
from emu_gmm.measures.empirical import EmpiricalMeasure
from emu_gmm.measures.synthetic import SyntheticMeasure
from emu_gmm.optimizer import (
    _LinearSolver,
    _OptimistixLM,
    _ScipyLM,
    _supports_args,
    _takes_manifold_spec,
    linear_solver,
    optimistix_lm,
)
from emu_gmm.penalty import PenaltyStrategy, _residual_vector
from emu_gmm.regularization import DiagonalTikhonov, _is_diagonal
from emu_gmm.runtime import maybe_warn_cpu_oversubscription
from emu_gmm.types import (
    CovarianceStrategy,
    Emu_GMM_DimensionError,
    Measure,
    OptimizationResult,
    Optimizer,
    ParamsLike,
    RegularizationStrategy,
    StructuralModel,
    WeightingStrategy,
)
from emu_gmm.weighting import ContinuouslyUpdated, Fixed


def _sample_observation(measure: Measure, theta_init: ParamsLike) -> Any | None:
    """Try to extract one sample observation from a measure for label probing.

    Returns ``None`` if the measure type doesn't expose a sample-extraction
    interface (in which case moment labels fall through to the kwarg or
    positional fallback).
    """
    if hasattr(measure, "_draws"):
        # SyntheticMeasure
        draws = measure._draws(theta_init)
        return draws[0]
    if hasattr(measure, "x"):
        # EmpiricalMeasure (future)
        return measure.x[0]
    return None


def _effective_n_per_moment(
    measure: Measure, theta_hat: ParamsLike, m: int
) -> Float[Array, " M"]:
    """Return effective sample size per moment coordinate.

    For SyntheticMeasure: a constant ``n_sim`` broadcast to length ``m``.
    For EmpiricalMeasure (future): ``sum_i d_ij * w_i`` per coordinate.
    Otherwise: ones (analytical measures have no sample size).
    """
    if hasattr(measure, "n_sim"):
        return jnp.full((m,), float(measure.n_sim))
    if hasattr(measure, "mask") and hasattr(measure, "weights"):
        return jnp.sum(measure.mask * measure.weights[:, None], axis=0)
    return jnp.ones(m)


def _binding_ridge(
    regularization: RegularizationStrategy, tau: Float[Array, ""]
) -> Float[Array, ""]:
    """Whether the regularisation ridge is "binding" relative to its threshold.

    Returns a traced 0-d boolean JAX array so the result can flow
    through ``jit`` / ``vmap`` without forcing a concrete-Python boundary.
    Only :class:`DiagonalTikhonov` exposes a ``tau_threshold``; other
    regularisers default to ``False``.
    """
    threshold = getattr(regularization, "tau_threshold", None)
    if threshold is None:
        return jnp.asarray(False)
    return jnp.asarray(tau) > jnp.asarray(threshold)


def _tau_saturated(
    regularization: RegularizationStrategy,
    V: Float[Array, "M M"],
    tau: Float[Array, ""],
) -> Float[Array, ""]:
    """Whether the ridge bisection *saturated* at its cap without repairing V.

    True exactly when ``regularization.apply(V) -> tau`` exhausted its tau
    upper bound with the joint PD/kappa feasibility test still failing at
    the returned ``V*`` --- i.e. the requested ``kappa_target`` is
    unattainable in the ridge family for this ``V`` (#205; the #202
    mechanism). Distinct from ``_binding_ridge`` (a successful repair
    with a visible tau) --- ``binding_ridge`` alone conflates the two.

    Returns a traced 0-d boolean JAX array (the ``_binding_ridge``
    pattern). Only :class:`~emu_gmm.regularization.DiagonalTikhonov`
    exposes the ``tau_saturated`` probe; other regularisers default to
    ``False``.
    """
    probe = getattr(regularization, "tau_saturated", None)
    if probe is None:
        return jnp.asarray(False)
    return jnp.asarray(probe(V, tau))


def _all_euclidean(manifold_spec: ManifoldSpec) -> bool:
    """True when every leaf is Euclidean and there is no gauge structure."""
    if manifold_spec.total_gauge_dim != 0:
        return False
    return all(isinstance(ls.manifold, Euclidean) for ls in manifold_spec.leaf_specs)


def _is_riemannian_optimizer(optimizer: Any) -> bool:
    """Detect a :class:`RiemannianOptimizer` by its ``manifold_spec`` param.

    A v1 :class:`~emu_gmm.types.Optimizer` has ``__call__(residual_fn,
    theta_init)``; a v2 :class:`~emu_gmm.manifolds.optimizer.RiemannianOptimizer`
    adds a third ``manifold_spec`` parameter. The signature is the
    distinguishing surface (plan §2.6 / §7). Thin wrapper over the shared
    :func:`emu_gmm.optimizer._takes_manifold_spec` predicate so the estimator
    and the iterated-weighting outer loop key on one source of truth.
    """
    return _takes_manifold_spec(optimizer)


def _resolve_optimizer(
    manifold_spec: ManifoldSpec,
    user_optimizer: Optimizer | RiemannianOptimizer | None,
) -> tuple[Any, str]:
    """Resolve the optimiser and the dispatch mode (``"v1"`` / ``"v2"``).

    Rules (plan §2.6 / §7):

    1. ``None`` + all-Euclidean -> ``optimistix_lm()``, ``"v1"``.
    2. ``None`` + any non-Euclidean leaf -> ``riemannian_lm()``, ``"v2"``.
    3. v1 optimiser + all-Euclidean -> ``"v1"`` (no adapter).
    4. v1 optimiser + any non-Euclidean leaf -> :class:`TypeError`.
    5. :class:`RiemannianOptimizer` -> ``"v2"``.
    """
    all_euc = _all_euclidean(manifold_spec)
    if user_optimizer is None:
        if all_euc:
            return optimistix_lm(), "v1"
        return riemannian_lm(), "v2"
    if _is_riemannian_optimizer(user_optimizer):
        return user_optimizer, "v2"
    # User supplied a v1-style Optimizer.
    if all_euc:
        return user_optimizer, "v1"
    raise TypeError(
        "estimate(): the supplied optimizer satisfies the v1 Optimizer "
        "protocol (residual_fn, theta_init) but theta_init has a "
        "non-Euclidean manifold leaf (e.g. Positive). Use "
        "emu_gmm.manifolds.riemannian_lm.riemannian_lm() (or pass "
        "optimizer=None to auto-dispatch) for manifold parameters."
    )


def _bounded_measure_supported(measure: Measure) -> bool:
    """Only built-in expectation implementations have a checked memory path."""
    return type(measure) in (EmpiricalMeasure, SyntheticMeasure, AnalyticalMeasure)


def _with_bounded_jacobian(optimizer: Any) -> Any:
    """Copy a native solver with bounded Jacobian work, including fallback."""
    if isinstance(optimizer, _LinearSolver):
        fallback = (
            _with_bounded_jacobian(optimizer.fallback)
            if optimizer.fallback is not None
            else None
        )
        return dataclasses.replace(
            optimizer, fallback=fallback, jacobian_memory="bounded"
        )
    if isinstance(optimizer, _OptimistixLM | _RiemannianLM):
        return dataclasses.replace(optimizer, jacobian_memory="bounded")
    if isinstance(optimizer, _ScipyLM | _RiemannianTR):
        # Their solves already use sequential finite differences or HVPs.
        return optimizer
    raise TypeError(
        "jacobian_memory='bounded' requires optimistix_lm(), "
        "riemannian_lm(), riemannian_tr(), scipy_lm(), or linear_solver() "
        "with a supported fallback"
    )


def _refuse_unverified_linear_under_cue(
    optimizer: Any, weighting: WeightingStrategy
) -> None:
    """Refuse an unverified linear step on a continuously-updated criterion (#271).

    A single unchecked step reports ``"converged"`` even if the whitened
    residual is nonlinear. Under continuously updated weighting this can
    happen with an affine moment. Check explicit solvers and nested linear
    fallbacks, with or without ``linear=True``.

    For constant covariance and an affine moment, ``verify=True`` can
    certify the same step. The estimator cannot establish constancy from
    the weighting strategy alone.
    """
    if not isinstance(weighting, ContinuouslyUpdated):
        return
    solver = optimizer
    while isinstance(solver, _LinearSolver):
        if not solver.verify:
            raise ValueError(
                "linear_solver(verify=False) is incompatible with "
                "ContinuouslyUpdated weighting (the default). Whitening can "
                "make even a linear moment nonlinear, so an unchecked step "
                "can falsely report convergence. Use linear_solver(verify=True) "
                "or a theta-independent weight such as weighting=Fixed(V0=V0), "
                "Identity(), or IteratedWeighting() (fixed within each inner solve)."
            )
        solver = solver.fallback


def _apply_linear_fast_path(
    optimizer: Any,
    dispatch_mode: str,
    manifold_spec: ManifoldSpec,
    weighting: WeightingStrategy,
) -> Any:
    """Wrap the resolved optimiser in the affine one-step fast path (``linear=True``).

    ``linear=True`` is the caller's **assertion** that the whitened moment is
    affine in :math:`\\theta` --- so the least-squares minimiser is reached in a
    single exact Gauss--Newton step, and the iterative optimiser is skipped
    entirely (``linear_solver(verify=False)``: one ``lstsq`` step, no
    certificate, no control flow --- the form that also wins under ``vmap`` /
    ``replicate``, where the certified path's ``lax.cond`` would degrade to a
    ``select`` that runs the fallback for every draw). Because the step is taken
    *unchecked*, the two failure modes the framework **can** detect are turned
    into loud errors rather than silently-wrong estimates:

    * **Manifold parameters** (``dispatch_mode != "v1"``): the one-step ``lstsq``
      is a Euclidean operation; a curved / gauge-quotient parameter has no such
      closed form. Refuse. A :class:`RiemannianOptimizer` also resolves to
      ``"v2"`` on all-Euclidean leaves, where the parameters are fine and the
      supplied optimiser is what cannot be wrapped; that is refused with its own
      message (#269).
    * **Continuously-updated weighting** can make the whitened residual
      nonlinear even for a linear moment. The estimator checks explicit
      linear solvers separately in :func:`_refuse_unverified_linear_under_cue`.

    The remaining failure mode --- a moment that is not in fact affine --- is the
    caller's declared responsibility (exactly the ``linear_solver(verify=False)``
    contract). Callers who want the framework to *verify* the one-step and fall
    back to an iterative solve on a failed first-order certificate should pass
    ``optimizer=linear_solver(verify=True)`` explicitly instead of ``linear=True``.
    """
    if dispatch_mode != "v1" and _all_euclidean(manifold_spec):
        raise TypeError(
            "estimate(linear=True) cannot wrap the supplied optimizer: it is a "
            "RiemannianOptimizer (its __call__ takes manifold_spec), and the "
            "linear fast path wraps v1 optimizers only. The parameters are "
            "Euclidean, so drop optimizer=, or pass "
            "optimizer=linear_solver(...) instead."
        )
    if dispatch_mode != "v1":
        raise TypeError(
            "estimate(linear=True) supports only Euclidean parameters: the "
            "one-step linear least-squares solution is a Euclidean operation, "
            "with no closed form on a curved / gauge-quotient manifold leaf "
            "(e.g. Positive, PSDFixedRank). Drop linear=True (the manifold "
            "solver handles the nonlinearity), or express the parameter on a "
            "Euclidean leaf if the moment really is affine in it."
        )
    if isinstance(optimizer, _LinearSolver):
        # An explicit ``optimizer=linear_solver(...)`` already provides the fast
        # path (possibly with verify=True); don't double-wrap it.
        return optimizer
    if isinstance(weighting, ContinuouslyUpdated):
        raise ValueError(
            "estimate(linear=True) is incompatible with ContinuouslyUpdated "
            "weighting. Whitening can make even a linear moment nonlinear. "
            "Use a theta-independent weight such as weighting=Fixed(V0=V0), "
            "Identity(), or IteratedWeighting() (fixed within each inner solve), "
            "or drop linear=True."
        )
    # verify=False: the assertion is honoured unchecked. ``fallback`` is unused
    # under verify=False but retained for symmetry with the certified path.
    return linear_solver(fallback=optimizer, verify=False)


# Sentinel so a literal ``theta_init=None`` is distinguishable from "unset".
_THETA_INIT_UNSET = object()


def _resolve_parameters(
    parameters: Any,
    theta_init: Any,
) -> Any:
    """Resolve the polymorphic ``parameters=`` / deprecated ``theta_init=`` pair.

    Returns the concrete starting-point PyTree (``theta_init``) the rest of
    the estimator consumes. This is **pure Python**, run before any tracing,
    so the class-vs-point dispatch never interferes with ``jit`` (#107).

    Dispatch (in order):

    * both ``parameters`` and ``theta_init`` supplied -> :class:`TypeError`
      (they are the same channel; ``theta_init`` is a deprecated alias).
    * ``parameters`` is a :class:`ParameterSpace` *subclass* -> ``.point()``
      (the deterministic per-field default point).
    * ``parameters`` is a :class:`ManifoldPoint` (a ``result.theta`` view)
      -> its raw ``theta_hat`` PyTree (warm start).
    * ``parameters`` is any other value (a :class:`ParameterSpace` instance,
      a ``@jdc.pytree_dataclass`` of ``ManifoldLeaf``, ``prev.theta_hat``,
      or a v1 scalar dataclass) -> used directly.
    * only ``theta_init`` supplied -> used directly (bitwise the v1 path).
    """
    # Local imports avoid a circular import at module load.
    from emu_gmm.parameter_space import ParameterSpace
    from emu_gmm.types import ManifoldPoint

    has_params = parameters is not None
    has_theta = theta_init is not _THETA_INIT_UNSET

    if has_params and has_theta:
        raise TypeError(
            "estimate()/build_estimator(): pass exactly one of "
            "parameters= or theta_init= (theta_init is a deprecated alias "
            "for parameters); got both."
        )
    if not has_params and not has_theta:
        raise TypeError(
            "estimate()/build_estimator(): missing required starting point; "
            "pass parameters= (a ParameterSpace class/instance or a theta "
            "PyTree). theta_init= is accepted as a deprecated alias."
        )

    resolved = parameters if has_params else theta_init

    # A ParameterSpace *subclass* (a class, not an instance) -> .point().
    if isinstance(resolved, type) and issubclass(resolved, ParameterSpace):
        return resolved.point()
    # A ManifoldPoint readout view (e.g. ``prev_result.theta``) -> raw pytree.
    if isinstance(resolved, ManifoldPoint):
        return resolved.theta_hat
    # Otherwise it is already a concrete starting-point PyTree.
    return resolved


def build_estimator(
    model: StructuralModel,
    *,
    measure: Measure,
    covariance: CovarianceStrategy,
    weighting: WeightingStrategy | None = None,
    regularization: RegularizationStrategy | None = None,
    optimizer: Optimizer | RiemannianOptimizer | None = None,
    parameters: Any = None,
    theta_init: Any = _THETA_INIT_UNSET,
    moment_names: tuple[str, ...] | None = None,
    penalty: PenaltyStrategy | None = None,
    linear: bool = False,
    jacobian_memory: str = "default",
) -> Callable[[ParamsLike, Measure], OptimizationResult]:
    """Build a re-usable estimator callable.

    Pays the one-time setup cost (label probing, anchored-ridge
    construction, residual-closure construction, jit compilation of
    the post-optimum inference block) at construction time. The
    returned callable ``f(theta_init, measure) -> EstimationResult``
    then runs the optimiser + inference, reusing the jit-compiled
    inner functions across calls.

    This matters at scale. With the bare :func:`estimate` entry point,
    each call rebuilds the residual closure and the inference block,
    so JAX's pjit cache (which keys on closure identity) misses every
    time --- optimistix LM ends up being re-traced per call. At
    N=1000 the perf review measured ~1.5 s per call; at N=58k
    (cereal-scale) it rises to 3.0-3.3 s. :func:`build_estimator`
    amortises that cost: on the second and subsequent calls with the
    same ``measure`` instance (or any pytree-equal structure once the
    factory's residual closure has been traced), the optimiser path
    hits the JAX compilation cache and runs the kernel directly.

    Parameters
    ----------
    model : :data:`StructuralModel`
        Per-observation residual function ``psi(x, theta) -> (M,) array``.
        Captured in the factory's closure; the returned callable does not
        accept a different model.
    measure : :class:`Measure`
        A template measure, used for label probing and ridge anchoring.
        Compiled reuse requires unchanged static configuration, leaf shapes
        and dtypes. Supported built-in measure/native solver combinations
        pass fresh data as
        traced leaves; unsupported combinations retain closure rebuilding.
    covariance : :class:`CovarianceStrategy`
        Captured in the factory's closure; fixed for the lifetime of the
        returned callable.
    weighting, regularization, optimizer, parameters, theta_init, moment_names, penalty, linear
        See :func:`estimate`.
    jacobian_memory : {"default", "bounded"}
        Opt into one-tangent-at-a-time Jacobian work in both the solve and
        postfit moment Jacobian. The default retains the existing QR and
        forward-mode paths.

    Returns
    -------
    Callable taking ``(theta_init, measure) -> EstimationResult``. The
    callable carries its construction kwargs as the function attribute
    ``_emu_gmm_factory_spec`` (a dict with keys ``model``,
    ``covariance``, ``weighting``, ``regularization``, ``optimizer``,
    ``penalty``, ``moment_names``, holding the *resolved* strategies ---
    defaults applied, optimiser dispatched). This is what lets
    :func:`emu_gmm.studies.replicate` rebuild a per-dataset estimator
    when asked for per-replicate ridge anchoring
    (``anchor_per_rep=True``; #142) without duplicating this factory's
    kwarg surface at the driver.
    """
    return _build_estimator(
        model,
        measure=measure,
        covariance=covariance,
        weighting=weighting,
        regularization=regularization,
        optimizer=optimizer,
        parameters=parameters,
        theta_init=theta_init,
        moment_names=moment_names,
        penalty=penalty,
        linear=linear,
        jacobian_memory=jacobian_memory,
        native_manifold_args=True,
    )


def _build_estimator(
    model: StructuralModel,
    *,
    measure: Measure,
    covariance: CovarianceStrategy,
    weighting: WeightingStrategy | None = None,
    regularization: RegularizationStrategy | None = None,
    optimizer: Optimizer | RiemannianOptimizer | None = None,
    parameters: Any = None,
    theta_init: Any = _THETA_INIT_UNSET,
    moment_names: tuple[str, ...] | None = None,
    penalty: PenaltyStrategy | None = None,
    linear: bool = False,
    jacobian_memory: str = "default",
    native_manifold_args: bool,
) -> Callable[[ParamsLike, Measure], OptimizationResult]:
    """Shared setup with explicit one-shot/factory native routing.

    One-shot native calls preserve their historical closure compilation;
    public factories additionally enable amortized traced-measure solves.
    Existing v1 args dispatch is independent of this choice (ledger Sec. 26).
    """
    # One-time at-risk-host warning before the first compile (#115).
    maybe_warn_cpu_oversubscription()
    # Resolve the polymorphic starting point (pure Python, pre-tracing): a
    # ParameterSpace class -> .point(); a ManifoldPoint view -> its raw
    # pytree; anything else used directly. theta_init= is a deprecated alias
    # for parameters= (#107).
    theta_init = _resolve_parameters(parameters, theta_init)
    if jacobian_memory not in ("default", "bounded"):
        raise ValueError("jacobian_memory must be 'default' or 'bounded'")
    if jacobian_memory == "bounded" and not _bounded_measure_supported(measure):
        raise TypeError(
            "jacobian_memory='bounded' requires a built-in Measure with "
            "a known bounded expectation path"
        )

    # Defaults.
    if weighting is None:
        weighting = ContinuouslyUpdated()
    if regularization is None:
        regularization = DiagonalTikhonov()
    apply_fixed_tau = getattr(regularization, "apply_fixed_tau", None)
    if not callable(apply_fixed_tau):
        raise TypeError(
            "estimate/build_estimator requires regularization.apply_fixed_tau(V, tau) "
            "to reapply the anchored ridge; a custom regularizer cannot use "
            "DiagonalTikhonov's formula implicitly"
        )

    # Manifold spec + optimiser dispatch (plan §2.6 / §7). For v1-style
    # all-Euclidean trees this resolves to optimistix_lm() and mode
    # "v1"; a non-Euclidean leaf (e.g. Positive) routes to RiemannianLM
    # with mode "v2".
    manifold_spec = params_mod.manifold_spec_from_params(theta_init)
    optimizer, dispatch_mode = _resolve_optimizer(manifold_spec, optimizer)

    # linear=True: caller asserts the whitened moment is affine in theta, so the
    # minimiser is one exact Gauss-Newton step -- wrap the resolved optimiser in
    # the one-step fast path (guarded against the manifold / CU cases where the
    # assertion cannot hold; see _apply_linear_fast_path).
    if linear:
        optimizer = _apply_linear_fast_path(
            optimizer, dispatch_mode, manifold_spec, weighting
        )
    _refuse_unverified_linear_under_cue(optimizer, weighting)
    if jacobian_memory == "bounded":
        optimizer = _with_bounded_jacobian(optimizer)

    # #124 kernel-path gate (factory-static). The traced-argument path
    # serves the ported surface: v1 scalar parameters, a standard
    # residual-path weighting, and an optimiser exposing the ``args``
    # channel. Native v2 solvers on registered built-in measures additionally
    # use their existing args cache (#113); unsupported custom combinations
    # retain their closure pathway.
    _optimizer_accepts_args = _supports_args(optimizer)

    # The flatten / Jacobian *representation* dispatch is independent of the
    # optimiser *calling-convention* dispatch above (#110). ``dispatch_mode``
    # ("v1"/"v2") picks the optimiser surface; it is "v1" for any all-Euclidean
    # tree, including one with NON-scalar Euclidean leaves (a plain matrix
    # parameter -- no gauge, no curvature, so optimistix_lm is correct). But the
    # v1 2-tuple ``flatten_params`` is scalar-only and raises on a non-scalar
    # ManifoldLeaf block, and ``measure.jacobian`` routes through it. So the
    # representation must key on whether every leaf is a 0-d *scalar*, NOT on
    # all-Euclidean. ``all_scalar`` reproduces the v1 bitwise path for genuine
    # scalar trees and the ambient (``flatten_params_with_spec``) path for any
    # non-scalar leaf, Euclidean or not.
    all_scalar = all(ls.ambient_shape == () for ls in manifold_spec.leaf_specs)

    # Native v2 solvers already cache two-argument solves. Limit this additive
    # path to known registered measures and native calling conventions; custom
    # measures/optimizers retain their existing closure behavior.
    _native_manifold_args_ok = (
        native_manifold_args
        and dispatch_mode == "v2"
        and type(optimizer) in (_RiemannianLM, _RiemannianTR)
        and type(measure) in (EmpiricalMeasure, SyntheticMeasure, AnalyticalMeasure)
    )

    _kernel_path_ok = (
        ((all_scalar and dispatch_mode == "v1") or _native_manifold_args_ok)
        and not getattr(weighting, "requires_outer_loop", False)
        and _optimizer_accepts_args
    )

    # #124 PR B (B1): the OUTER-LOOP branch rides the args channel too,
    # but deliberately NOT through the single-solve gate above -- the
    # weighting's ``outer_loop_driver`` (not the estimator) owns the
    # solve sequencing, so the estimator's contribution is to hand the
    # driver factory-built kernels and let it thread
    # ``args=(measure, L0_k)`` per inner solve. The gate mirrors
    # ``_kernel_path_ok`` minus the weighting condition, plus a
    # signature probe on the driver: a third-party outer-loop strategy
    # written to the OLD ``outer_loop_driver`` signature simply never
    # receives the new kwargs and keeps the legacy closure pathway
    # (back-compat by capability detection, same pattern as
    # ``_supports_args``).
    _outer_driver = getattr(weighting, "outer_loop_driver", None)
    _driver_accepts_kernels = False
    # #146: the legacy-path driver needs ``manifold_spec`` to unflatten a
    # non-scalar parameter space. Probe for it with the same capability
    # detection used for the kernels, so an OLD-signature third-party
    # driver simply never receives the kwarg.
    _driver_accepts_manifold_spec = False
    _driver_accepts_optimizer_spec = False
    if _outer_driver is not None:
        try:
            _driver_params = inspect.signature(_outer_driver).parameters
            _driver_accepts_kernels = "fixed_kernel" in _driver_params
            _driver_accepts_manifold_spec = "manifold_spec" in _driver_params
            _driver_accepts_optimizer_spec = "optimizer_manifold_spec" in _driver_params
        except (TypeError, ValueError):
            _driver_accepts_kernels = False
            _driver_accepts_manifold_spec = False
    _outer_args_ok = (
        (
            (all_scalar and dispatch_mode == "v1")
            or (_native_manifold_args_ok and _driver_accepts_optimizer_spec)
        )
        and getattr(weighting, "requires_outer_loop", False)
        and _optimizer_accepts_args
        and _driver_accepts_kernels
    )

    # Capture the template measure so subsequent calls can detect
    # identity reuse and short-circuit residual-closure rebuilding.
    template_measure = measure

    # Probe M by evaluating the expectation once at theta_init.
    m_probe = template_measure.expectation(model, theta_init)
    m_probe_arr = jnp.asarray(m_probe)
    if m_probe_arr.ndim == 0 or m_probe_arr.shape[0] == 0:
        raise Emu_GMM_DimensionError(
            "estimate() requires M >= 1 moments; the supplied measure "
            "returned an empty moment vector at theta_init. For a "
            "degenerate zero-moment problem there is nothing to estimate; "
            "for a zero-parameter, M-moment over-identifying-restrictions "
            "J-test use the helper requested in issue #29 "
            "(``emu_gmm.j_test``), once it lands."
        )
    M = int(m_probe_arr.shape[0])

    # Probe K from the parameter dataclass before touching
    # ``flatten_params`` (which fails with an opaque ``jnp.stack of
    # empty list`` error when the dataclass has zero fields).
    K_probe = len(tuple(params_mod.param_names(theta_init)))
    if K_probe == 0:
        raise Emu_GMM_DimensionError(
            "estimate() requires K >= 1 parameters; the supplied "
            "theta_init has no fields. For a zero-parameter, M-moment "
            "J-test of over-identifying restrictions use the helper "
            "requested in issue #29 (``emu_gmm.j_test``), once it lands."
        )
    # Under-identification guard on the *identified ambient* dimension
    # (Phase 4 / INT-01 / R5/R9). The information matrix is the ambient
    # horizontal-projected sandwich G' Lambda G of size
    # ``total_dimension`` with an exact ``total_gauge_dim`` gauge
    # nullspace; the rank available to identify parameters is therefore
    # ``total_dimension - total_gauge_dim``. For v1 / all-Euclidean /
    # scalar-Positive trees ``total_dimension == K_probe`` and
    # ``total_gauge_dim == 0``, so this reduces to ``K_probe > M`` exactly
    # (bitwise v1 non-regression). For Product(PSDFixedRank(5,2),
    # Euclidean(1)): identified == 11 - 1 == 10, so M >= 10 is required.
    identified_dim = manifold_spec.total_dimension - manifold_spec.total_gauge_dim
    if identified_dim > M:
        raise Emu_GMM_DimensionError(
            f"estimate() requires M >= K_id, the identified parameter "
            f"dimension (over-/just-identified); got M={M} moments and "
            f"K_id={identified_dim} (= total_dimension "
            f"{manifold_spec.total_dimension} - gauge "
            f"{manifold_spec.total_gauge_dim}) (under-identified). "
            "For v1 / scalar trees K_id == K (the parameter count). "
            "An under-identified problem has rank-deficient G' V^{-1} G "
            "and yields inf/nan Sigma_theta. Reduce the parameter count, "
            "add moments, or impose an identifying restriction."
        )

    # Probe for labelled output by calling model on one sample
    # observation, if the measure exposes one.
    x_sample = _sample_observation(template_measure, theta_init)
    model_return = (
        prepare_row_model(model, template_measure, theta_init)(x_sample)
        if x_sample is not None
        else None
    )

    # Resolve all labels.
    param_names = tuple(params_mod.param_names(theta_init))
    moment_names_resolved = labels_mod.resolve_moment_names(
        model_return=model_return,
        kwarg_names=moment_names,
        m=M,
    )
    variable_names: tuple[str, ...] = ()
    if x_sample is not None:
        x_arr = jnp.asarray(x_sample)
        if x_arr.ndim >= 1:
            variable_names = tuple(f"v_{i}" for i in range(int(x_arr.shape[0])))
    label_context = labels_mod.LabelContext(
        param_names=param_names,
        moment_names=moment_names_resolved,
        variable_names=variable_names,
    )

    # Flatten the template parameters --- the treedef pinned here is
    # used for unflatten on every call. For v1 / all-Euclidean trees the
    # v1 2-tuple ``flatten_params`` produces a scalar-only treedef and
    # ``unflatten_params`` reindexes scalars (manifold_spec=None). For a
    # v2 manifold tree (non-scalar ManifoldLeaf blocks) we take the
    # manifold-aware 3-tuple ``flatten_params_with_spec`` so the treedef
    # descends into each ManifoldLeaf and every later unflatten passes
    # ``manifold_spec`` to reshape the ambient blocks (Phase 4 / R19).
    # ``unflatten_spec`` is None on the scalar-only path -> v1 unflatten is
    # bitwise unchanged. Keyed on ``all_scalar`` (not ``dispatch_mode``) so a
    # non-scalar Euclidean tree takes the ambient flatten too (#110).
    if not all_scalar:
        _, treedef, flat_layout_spec = params_mod.flatten_params_with_spec(theta_init)
        flat_leaf_shapes = tuple(
            leaf.ambient_shape for leaf in flat_layout_spec.leaf_specs
        )
        unflatten_spec: ManifoldSpec | None = manifold_spec
    else:
        _, treedef = params_mod.flatten_params(theta_init)
        flat_leaf_shapes = ()
        unflatten_spec = None
    # Anchor-once-then-freeze tau policy (design.org §5; CLAUDE.md
    # commitment 3).
    V0 = covariance.covariance(model, theta_init, template_measure)
    _V0_star, tau_anchor = regularization.apply(V0)
    tau_anchor = jnp.asarray(tau_anchor)
    # #205: did the anchor apply() SATURATE (tau exhausted at its cap with
    # the joint PD/kappa feasibility test still failing at V*), rather than
    # repair? The bisection only runs here --- the anchored path re-applies
    # the frozen tau_anchor --- so the flag is a property of the anchor,
    # like tau_anchor itself. Traced 0-d bool; False for regularisers
    # without the concept (the _binding_ridge pattern).
    tau_saturated_anchor = _tau_saturated(regularization, V0, tau_anchor)
    # Native mode and tau share the same anchor (ledger Section 24).
    # Exact type identity preserves custom subclass two-argument overrides.
    diagonal_mode_anchor = (
        _is_diagonal(V0) if type(regularization) is DiagonalTikhonov else None
    )

    def _apply_anchored(V: Float[Array, "M M"]) -> Float[Array, "M M"]:
        """Apply the anchored tau and, for the native regularizer, its mode."""
        if type(regularization) is DiagonalTikhonov:
            return apply_fixed_tau(V, tau_anchor, diagonal_mode=diagonal_mode_anchor)
        return apply_fixed_tau(V, tau_anchor)

    # Detect whether the measure / covariance combination supports the
    # shared ``expectation_and_contributions`` primitive.
    try:
        _cov_sig = inspect.signature(covariance.covariance)
        _cov_accepts_cache = "cached_intermediates" in _cov_sig.parameters
    except (TypeError, ValueError):
        _cov_accepts_cache = False
    if _cov_accepts_cache and hasattr(
        template_measure, "expectation_and_contributions"
    ):
        _cache_attr_name: str | None = "expectation_and_contributions"
    elif _cov_accepts_cache and hasattr(template_measure, "moments_and_contributions"):
        _cache_attr_name = "moments_and_contributions"
    else:
        _cache_attr_name = None

    # ------------------------------------------------------------------
    # The residual CORE (#124): one pure function of
    # ``(theta_flat, measure, weighting_obj)`` is the single source of
    # truth for the whitened residual. The traced-argument kernel and
    # the legacy closure path are both thin bindings of this core, so
    # the two execution models agree by construction (float-identical;
    # not bit-for-bit, because the jit boundaries differ).
    penalty_residuals = getattr(penalty, "residuals", None)

    def _residual_core(
        theta_flat: Float[Array, " K"],
        measure_arg: Measure,
        weighting_for_solve: WeightingStrategy,
    ) -> Float[Array, " M"]:
        theta = params_mod.unflatten_params(
            theta_flat, treedef, manifold_spec=unflatten_spec
        )
        if _cache_attr_name is not None:
            # The attr NAME is a factory-time (static) dispatch decision
            # made against the template measure's type; fetching the
            # bound method on the traced instance here is what lets a
            # fresh same-class measure ride the same trace (#124).
            cached = getattr(measure_arg, _cache_attr_name)(model, theta)
            m = cached[0]
            V = cast(Any, covariance).covariance(
                model,
                theta,
                measure_arg,
                cached_intermediates=cached,
            )
        else:
            m = measure_arg.expectation(model, theta)
            V = covariance.covariance(model, theta, measure_arg)
        V_star = _apply_anchored(V)
        y = weighting_for_solve.whitening_residual(m, V_star, theta)
        if penalty is None:
            return y
        if callable(penalty_residuals):
            extra = _residual_vector(penalty_residuals(theta))
            return jnp.concatenate([y, extra])
        # The objective is ||y||^2 + p(theta); appending sqrt(p)
        # as a residual row reproduces it exactly under ||.||^2.
        # p is C^infty and >= 0, but sqrt(p) has a singular
        # gradient where p = 0. We lift with a tiny floor so the
        # LM Jacobian is finite at exact zero. The floor (1e-30)
        # is far below float64 tolerance and dominated by any
        # nonzero p.
        p = penalty.penalty(theta)
        extra = jnp.sqrt(p + 1e-30)
        return jnp.concatenate([y, jnp.atleast_1d(extra)])

    # The traced-argument kernel: optimistix's own ``fn(y, args)`` shape,
    # built ONCE at factory time so its identity is the trace-cache key.
    # ``args`` is the measure; the factory ``weighting`` is closed over
    # (a pytree constant). Fresh same-structure measures are new leaf
    # values on an existing trace -- the #124 no-retrace property.
    def _residual_kernel(
        theta_flat: Float[Array, " K"],
        measure_arg: Measure,
    ) -> Float[Array, " M"]:
        return _residual_core(theta_flat, measure_arg, weighting)

    # ------------------------------------------------------------------
    # #124 PR B (B1): factory-level kernels for the outer-loop
    # (IteratedWeighting) path. Three pieces, all with factory-stable
    # identities so every outer step and every repeated fit shares one
    # trace per shape signature:
    #
    # (a) The Fixed-weight inner-solve kernel,
    #     ``args = (measure, L0_k)``. The :class:`Fixed` instance is
    #     constructed INSIDE the kernel from the traced ``L0`` leaf
    #     rather than inlining ``forward_solve``: ``Fixed`` is a pytree
    #     dataclass whose only state is ``L0`` (its ``__init__`` does no
    #     numerics when given ``L0=``), so building it under trace is
    #     free, and routing through ``_residual_core`` +
    #     ``Fixed.whitening_residual`` keeps the single-source-of-truth
    #     property: the args path and the legacy
    #     ``make_residual_fn(fixed_k)`` closure are bindings of the SAME
    #     math (penalty row, cached-intermediates dispatch and all), so
    #     they agree by construction.
    def _fixed_residual_kernel(
        theta_flat: Float[Array, " K"],
        args: tuple[Measure, Float[Array, "M M"]],
    ) -> Float[Array, " M"]:
        measure_arg, L0 = args
        return _residual_core(theta_flat, measure_arg, Fixed(L0=L0))

    # (b) The V-refresh kernel: ``L0_k = chol(ridge(V(theta_k)))``, the
    #     anchor for outer step k -- exactly what the legacy driver's
    #     ``Fixed.from_V0(apply_ridge(V_k))`` computes, jitted once at
    #     factory. Without it the driver's eager ``covariance``
    #     call re-executes ``vmap(psi)`` at every outer step.
    def _anchored_chol_core(
        theta_flat: Float[Array, " K"],
        measure_arg: Measure,
    ) -> Float[Array, "M M"]:
        theta = params_mod.unflatten_params(
            theta_flat, treedef, manifold_spec=unflatten_spec
        )
        if _cache_attr_name is not None:
            cached = getattr(measure_arg, _cache_attr_name)(model, theta)
            V = cast(Any, covariance).covariance(
                model,
                theta,
                measure_arg,
                cached_intermediates=cached,
            )
        else:
            V = covariance.covariance(model, theta, measure_arg)
        return cho.cholesky(_apply_anchored(V))

    _anchored_chol_kernel = jax.jit(_anchored_chol_core)

    # (c) The CU-fallback kernel jitted once: the driver evaluates the
    #     user-facing ``final_objective`` at termination through this,
    #     so the post-loop evaluation costs no retrace per fit either.
    _residual_kernel_jit = jax.jit(_residual_kernel)

    # Residual closure factory (legacy path: outer-loop weightings, v2
    # manifold dispatch, optimisers without the ``args`` channel).
    # ``measure_local`` is captured in the closure so jit / pjit cache
    # identity is preserved on subsequent calls with the same measure
    # instance.
    def _make_residual_fn(
        weighting_for_solve: WeightingStrategy,
        measure_local: Measure,
    ) -> Callable[[Float[Array, " K"]], Float[Array, " M"]]:
        def residual_fn(
            theta_flat: Float[Array, " K"],
        ) -> Float[Array, " M"]:
            return _residual_core(theta_flat, measure_local, weighting_for_solve)

        return residual_fn

    # Pre-build the residual closure for the template measure --- this
    # is what gives subsequent calls (with the same measure) their
    # closure-identity-based cache hits inside the optimiser.
    _residual_fn_template = _make_residual_fn(weighting, template_measure)

    # ------------------------------------------------------------------
    # Post-optimum inference, jit'd once per factory. Built as a
    # measure-parameterised closure factory so that calls with a
    # different measure object correctly rebuild the inference closure
    # (preserving correctness), but the *same* measure path reuses the
    # cached jit entry.
    # Identified-parameter count: ambient total_dimension minus the
    # gauge nullspace. For the v1 all-Euclidean path total_gauge_dim==0
    # and total_dimension==K, so this recovers J_dof = M - K. For a
    # Positive(1,1) leaf gauge_dim==0 too, so J_dof = M - 1.
    dim_info = manifold_spec.total_dimension - manifold_spec.total_gauge_dim
    half_M_minus_K_overidentified = (M - dim_info) > 0
    J_dof = max(M - dim_info, 0)

    # Post-optimum inference CORE (#124): pure in (theta_flat, measure),
    # the single implementation behind both the traced-argument kernel
    # (jitted once at factory; fresh same-structure measures share the
    # trace) and the legacy per-measure closure wrapper below.
    def _inference_core(
        # theta_flat has length total_ambient_dim == total_dimension
        # (the ambient tangent dim D), which equals the field count K
        # only for v1 / all-scalar trees.
        theta_flat: Float[Array, " D"],
        measure_arg: Measure,
    ) -> tuple[
        Float[Array, "D D"],  # Sigma_theta_arr
        Float[Array, "M M"],  # V_star_hat
        Float[Array, ""],  # J_stat
        Float[Array, ""],  # kappa_V
        Float[Array, ""],  # tau_hat
        Float[Array, "D D"],  # info_matrix
        Float[Array, " M"],  # m_hat
        Float[Array, "M M"],  # L_hat
        Float[Array, " M"],  # y_hat
        Float[Array, "M D"],  # G_hat
        Float[Array, "M M"],  # V_hat
        Float[Array, ""],  # cholesky_pivot_min
        Float[Array, ""],  # final_gradient_norm
        Float[Array, ""],  # J_pvalue
        Float[Array, ""],  # J_pvalue_adjusted
        Float[Array, ""],  # sigma_meat_indefinite (0/1; #138)
        Float[Array, ""],  # v_star_indefinite (0/1; regulariser saturated)
        Float[Array, "M D"],  # moment_jacobian (G_riem, horizontal-projected)
        Float[Array, "M M"],  # weighting_matrix (realised Lambda)
        Float[Array, " D"],  # gradient (grad Q at theta_hat, ambient tangent)
    ]:
        theta_local = params_mod.unflatten_params(
            theta_flat, treedef, manifold_spec=unflatten_spec
        )
        if _cache_attr_name is not None:
            cached = getattr(measure_arg, _cache_attr_name)(model, theta_local)
            m_local = cached[0]
            V_local = cast(Any, covariance).covariance(
                model,
                theta_local,
                measure_arg,
                cached_intermediates=cached,
            )
        else:
            m_local = measure_arg.expectation(model, theta_local)
            V_local = covariance.covariance(model, theta_local, measure_arg)
        V_star_local = _apply_anchored(V_local)
        L_local = cho.cholesky(V_star_local)
        y_local = weighting.whitening_residual(m_local, V_star_local, theta_local)
        J_local = jnp.sum(y_local * y_local)
        # G = d m / d theta_flat at the FIXED theta_hat (commitment 5 /
        # delta method; AD of the MOMENT function, never through the
        # solver). For the v1 path this is exactly ``measure.jacobian``
        # (which itself ``jacfwd``s the unflatten->expectation closure),
        # kept verbatim so v1 stays bitwise. For any non-scalar tree
        # ``measure.jacobian`` would route through the v1 scalar-only
        # flatten and raise on a non-scalar ManifoldLeaf block, so we
        # AD a manifold-aware unflatten->expectation closure inline; the
        # result is the same (M, total_dimension) ambient Jacobian.
        # Keyed on ``all_scalar`` (not ``dispatch_mode``) so a non-scalar
        # Euclidean tree takes the inline AD path too (#110).
        if jacobian_memory == "bounded" and not (
            all_scalar
            and isinstance(measure_arg, AnalyticalMeasure)
            and measure_arg.jacobian_fn is not None
        ):

            def _moment_of_flat(tf: Float[Array, " K"]) -> Float[Array, " M"]:
                th = params_mod.unflatten_params(
                    tf, treedef, manifold_spec=unflatten_spec
                )
                return jnp.asarray(measure_arg.expectation(model, th))

            G_local = columnwise_jacobian(_moment_of_flat, theta_flat)
        elif not all_scalar:

            def _moment_of_flat(tf: Float[Array, " K"]) -> Float[Array, " M"]:
                th = params_mod.unflatten_params(
                    tf, treedef, manifold_spec=unflatten_spec
                )
                return jnp.asarray(measure_arg.expectation(model, th))

            G_local = jax.jacfwd(_moment_of_flat)(theta_flat)
        else:
            G_local_raw = measure_arg.jacobian(model, theta_local)
            if hasattr(G_local_raw, "array"):
                G_local_raw = G_local_raw.array
            G_local = jnp.asarray(G_local_raw)
        # Per-leaf G_riem assembly (Phase 4 / BUG-A / R4/R7). Iterate
        # over the manifold spec's leaves -- NOT range(K) over field
        # count -- slicing each leaf's ambient column block
        # ``G_local[:, offset:offset+size]``, scaling by the leaf's
        # retraction differential (the unit Convention-B differential
        # at v=0 for every native retraction, so this is the identity),
        # and applying the leaf's HORIZONTAL projection (a Lyapunov
        # solve for PSDFixedRank; identity for Euclidean / Positive) so
        # the gauge / vertical directions carry no information. ALL
        # ambient columns flow through -> G_riem is (M, total_dimension)
        # with no silent column drop. For v1 / all-scalar trees each
        # block is one column, the differential is 1, and the
        # projection is the identity, so G_riem == G_local bitwise.
        riem_blocks = []
        for ls in manifold_spec.leaf_specs:
            size = int(np.prod(ls.ambient_shape)) if ls.ambient_shape != () else 1
            block = G_local[:, ls.offset : ls.offset + size]  # (M, size)
            diff = ls.manifold.retraction_differential(
                theta_flat[ls.offset : ls.offset + size]
            )
            block = jnp.asarray(diff) * block
            if ls.ambient_shape == () or ls.manifold.gauge_dim == 0:
                # Scalar / Euclidean / Positive leaf: horizontal
                # projection is the identity (bitwise v1 path).
                riem_blocks.append(block)
            else:
                # Non-scalar gauge-bearing leaf (PSDFixedRank): reshape
                # the point block to ambient_shape and project each
                # of the M Jacobian rows row-by-row onto the horizontal
                # subspace, then ravel back to (M, size).
                pt = jnp.reshape(
                    theta_flat[ls.offset : ls.offset + size], ls.ambient_shape
                )
                manifold = ls.manifold
                shape = ls.ambient_shape

                def _proj_row(
                    row: Float[Array, " size"],
                    _pt: Any = pt,
                    _m: Any = manifold,
                    _shape: Any = shape,
                    _size: int = size,
                ) -> Float[Array, " size"]:
                    row_m = jnp.reshape(row, _shape)
                    proj = _m.projection(_pt, row_m)
                    return jnp.reshape(proj, (_size,))

                riem_blocks.append(jax.vmap(_proj_row)(block))
        G_riem = jnp.concatenate(riem_blocks, axis=1)  # (M, total_dimension)

        # ------------------------------------------------------------------
        # Sigma_theta as the weighting-aware SANDWICH (#133, from the
        # 2026-06-09 design review, point 3). The pre-#133 formula
        # ``pinv(G' (V*)^{-1} G)`` is inverse-information under the
        # EFFICIENT weighting; it mis-states the variance whenever the
        # weighting actually used is not (V*)^{-1} at theta_hat
        # (Identity / Fixed(V0)) or the ridge binds (V* != V). The
        # general form is
        #
        #   Sigma = B^+ (G' Lambda V Lambda G) B^+,   B = G' Lambda G,
        #
        # with Lambda the weighting ACTUALLY used and the UNREGULARIZED
        # V as the meat. The whitening protocol is itself the generic
        # Lambda-applicator: every strategy's whitening_residual is
        # linear in m (y = L_w^{-1} m), so vmapping it over columns
        # yields L_w^{-1} G and L_w^{-1} V L_w^{-T} without any new
        # protocol surface. When Lambda = V^{-1} exactly (CU at
        # convergence with tau = 0) the meat collapses to the bread and
        # the sandwich to B^{-1} -- float-identical to the pre-#133
        # value, not bitwise (C = L^{-1} V L^{-T} == I only in exact
        # arithmetic).
        def _whiten_cols(mat: Float[Array, "M X"]) -> Float[Array, "M X"]:
            return jax.vmap(
                lambda col: weighting.whitening_residual(
                    col, V_star_local, theta_local
                ),
                in_axes=1,
                out_axes=1,
            )(mat)

        Zw_local = _whiten_cols(G_riem)  # (M, D): L_w^{-1} G
        info_local = Zw_local.T @ Zw_local  # bread: G' Lambda G
        # Meat core: C = L_w^{-1} V_local L_w^{-T} (V symmetric, so
        # whiten the columns, then the columns of the transpose).
        C_half = _whiten_cols(jnp.asarray(V_local))  # L_w^{-1} V
        C_local = _whiten_cols(C_half.T)  # L_w^{-1} V L_w^{-T}
        meat_local = Zw_local.T @ C_local @ Zw_local  # G' Lambda V Lambda G
        meat_local = 0.5 * (meat_local + meat_local.T)
        # Gauge-aware pseudo-inverse of the BREAD (Phase 4 / BUG-B /
        # R6/R8): drop ``total_gauge_dim`` smallest eigenvalues BY
        # COUNT. The gauge nullspace passes through the sandwich
        # unchanged: G_riem annihilates the gauge directions, so bread
        # and meat carry them as exact nullspace and B^+ pins them to
        # zero on both sides.
        bread_pinv = pinv_eigvalrule(
            info_local, drop_smallest=manifold_spec.total_gauge_dim
        )
        Sigma_local = bread_pinv @ meat_local @ bread_pinv
        Sigma_local = 0.5 * (Sigma_local + Sigma_local.T)
        # Materialise the realised weighting matrix Lambda = L_w^{-T} L_w^{-1}
        # (the actual metric in m' Lambda m, whatever the weighting strategy):
        # whitening the identity gives Wi = L_w^{-1}, so Lambda = Wi' Wi and
        # G' Lambda G / G' Lambda V Lambda G are the SAME quantities as
        # info_local / meat_local -- but re-associated (Lambda materialised
        # first), so the Law reproduces Sigma to machine precision (~1e-16), NOT
        # literally bit-for-bit. This is the ingredient the OptimizationResult/
        # EstimatorLaw split hands to the Law so it can (re)assemble the
        # ridge-correct sandwich itself.
        Wi_local = _whiten_cols(jnp.eye(G_riem.shape[0], dtype=G_riem.dtype))
        weighting_matrix_local = Wi_local.T @ Wi_local
        weighting_matrix_local = 0.5 * (
            weighting_matrix_local + weighting_matrix_local.T
        )
        # #138 diagnose-loudly policy: an indefinite meat (raw V
        # indefinite in the binding-ridge regime) can push diag(Sigma)
        # negative; standard_errors maps that to NaN BY DESIGN. Surface
        # the event as a traced flag rather than silently emitting NaN.
        sigma_meat_indefinite_local = jnp.any(jnp.diag(Sigma_local) < 0.0)
        # Regulariser-saturation guard (diagnose-loudly): the diagonal
        # ridge family cannot repair every V -- an exactly-zero diagonal
        # entry (a zero-support moment) is invariant under
        # V + tau*diag(V), so apply() saturates at its tau upper bound
        # and V* stays singular / indefinite. cholesky(V*) then NaNs the
        # criterion, J and the SEs BY DESIGN; surface the event as a
        # traced flag off the FINAL V* whose Cholesky drives J/SEs. The
        # negated predicate maps NaN eigenvalues to True (flagged).
        lam_min_v_star = jnp.linalg.eigvalsh(0.5 * (V_star_local + V_star_local.T))[0]
        v_star_indefinite_local = ~(lam_min_v_star > 0.0)
        kappa_local = jnp.linalg.cond(V_star_local)
        pivot_min_local = jnp.min(jnp.diag(L_local))

        def _half(tf: Float[Array, " K"]) -> Float[Array, ""]:
            # The factory weighting's residual -- for IteratedWeighting
            # this is its CU fallback, matching the pre-#124 behaviour
            # (the closure path passed a factory-weighting residual_fn).
            r = _residual_core(tf, measure_arg, weighting)
            return 0.5 * jnp.sum(r * r)

        grad_vec_local = jax.grad(_half)(theta_flat)
        grad_norm_local = jnp.linalg.norm(grad_vec_local)
        if half_M_minus_K_overidentified:
            J_pv = jax.scipy.stats.chi2.sf(J_local, J_dof)
            J_pv_adj_binding = regularization_adjusted_pvalue(
                J_local,
                V_local,
                V_star_local,
                G_local,
                gauge_nullspace_dim=manifold_spec.total_gauge_dim,
            )
            binding_flag = jnp.asarray(_binding_ridge(regularization, tau_anchor))
            J_pv_adj = jnp.where(binding_flag, J_pv_adj_binding, J_pv)
        else:
            J_pv = jnp.asarray(jnp.nan)
            J_pv_adj = jnp.asarray(jnp.nan)
        return (
            Sigma_local,
            V_star_local,
            J_local,
            kappa_local,
            tau_anchor,
            info_local,
            jnp.asarray(m_local),
            L_local,
            y_local,
            G_local,
            V_local,
            pivot_min_local,
            grad_norm_local,
            J_pv,
            J_pv_adj,
            sigma_meat_indefinite_local,
            v_star_indefinite_local,
            G_riem,
            weighting_matrix_local,
            grad_vec_local,
        )

    # The traced-argument inference kernel (#124): jitted ONCE at factory
    # time over (theta_flat, measure); fresh same-structure measures are
    # new leaf values on the existing trace.
    _inference_kernel_jit = jax.jit(_inference_core)

    def _make_compute_inference_jit(
        measure_local: Measure,
    ) -> Callable[[Float[Array, " K"]], tuple[Any, ...]]:
        """Legacy per-measure closure over the shared inference core."""

        def _compute_inference(theta_flat: Float[Array, " D"]) -> tuple[Any, ...]:
            return _inference_core(theta_flat, measure_local)

        return jax.jit(_compute_inference)

    # Pre-build the inference closure for the template measure so
    # subsequent same-measure calls on the legacy path hit the jit cache.
    _compute_inference_jit_template = _make_compute_inference_jit(template_measure)

    def _run(
        theta_init_call: ParamsLike,
        measure_call: Measure,
    ) -> OptimizationResult:
        # FIX 4: the returned callable's first arg is polymorphic too, routed
        # through the SAME pure-Python resolver as estimate()/build_estimator()
        # (a ParameterSpace subclass -> .point(); a ManifoldPoint view ->
        # .theta_hat; anything else used directly). This runs before any
        # tracing, so the class-vs-point dispatch never interferes with jit.
        # ``parameters=theta_init_call`` / ``theta_init=_THETA_INIT_UNSET``
        # selects the parameters channel; a plain theta PyTree falls straight
        # through unchanged (bitwise the prior run() path).
        theta_init_call = _resolve_parameters(theta_init_call, _THETA_INIT_UNSET)
        if jacobian_memory == "bounded" and not _bounded_measure_supported(
            measure_call
        ):
            raise TypeError(
                "jacobian_memory='bounded' requires a built-in Measure with "
                "a known bounded expectation path"
            )
        if not all_scalar:
            # Manifold-aware flatten: the v1 2-tuple raises on non-scalar
            # ManifoldLeaf blocks (R19). A RiemannianOptimizer ignores
            # ``theta_init_flat`` (it consumes the pytree directly), but for a
            # non-scalar Euclidean tree on the v1 optimiser path the ambient
            # buffer below IS what optimistix consumes -- either way it must
            # flatten without raising. Keyed on ``all_scalar`` (#110).
            theta_init_flat, call_treedef, call_spec = (
                params_mod.flatten_params_with_spec(theta_init_call)
            )
            call_leaf_shapes = tuple(
                leaf.ambient_shape for leaf in call_spec.leaf_specs
            )
        else:
            theta_init_flat, call_treedef = params_mod.flatten_params(theta_init_call)
            call_leaf_shapes = ()
        if call_treedef != treedef or call_leaf_shapes != flat_leaf_shapes:
            raise ValueError(
                "build_estimator: call-time parameters must match the "
                "template parameter tree and leaf shapes"
            )
        # #124 dispatch: the traced-argument kernel path serves any
        # measure of the template's class (same-class is what the
        # factory-time cache/label/anchor decisions assumed) -- fresh
        # same-structure measures are new leaf values on the existing
        # trace, and different shapes retrace once per shape signature.
        use_traced_path = _kernel_path_ok and type(measure_call) is type(
            template_measure
        )
        # #124 PR B (B1): the outer-loop args branch shares the
        # same-class condition (the factory-time cache/label/anchor
        # decisions assumed the template's class).
        use_outer_args = _outer_args_ok and type(measure_call) is type(template_measure)
        if use_traced_path or use_outer_args:
            residual_fn = None  # unused on the kernel paths
            compute_inference_jit = None
        # Legacy closure path: reuse the pre-built residual / inference
        # closures when the measure identity matches the template. The
        # pjit cache inside optimistix keys on the residual_fn closure
        # identity, so this is what delivers the second-call no-retrace
        # property on this path.
        elif measure_call is template_measure:
            residual_fn = _residual_fn_template
            compute_inference_jit = _compute_inference_jit_template
        else:
            residual_fn = _make_residual_fn(weighting, measure_call)
            compute_inference_jit = _make_compute_inference_jit(measure_call)

        iterated_status: str | None = None
        # Dispatch by the WeightingStrategy protocol's optional
        # ``requires_outer_loop`` flag rather than by isinstance against
        # IteratedWeighting. Third-party strategies that need their own
        # Python-level outer loop can opt in by setting
        # ``requires_outer_loop = True`` and implementing
        # ``outer_loop_driver`` with the documented signature.
        if getattr(weighting, "requires_outer_loop", False):
            # The CU-fallback residual is the user-facing whitened
            # residual of the strategy (its ``whitening_residual`` is
            # the CU form for IteratedWeighting and equivalent for any
            # other outer-loop strategy). The driver uses it to report
            # ``final_objective`` consistent with that fallback. On the
            # args branch (#124 PR B) it is served by the factory's
            # jitted CU kernel -- the eager glue lambda binds the
            # call-time measure, but the trace lives on the stable
            # ``_residual_kernel_jit`` so the one post-loop evaluation
            # costs no retrace per fit.
            if use_outer_args:
                cu_residual_fn: Any = lambda tf: _residual_kernel_jit(  # noqa: E731
                    tf, measure_call
                )
                kernel_kwargs: dict[str, Any] = {
                    "fixed_kernel": _fixed_residual_kernel,
                    "chol_kernel": _anchored_chol_kernel,
                }
            else:
                cu_residual_fn = residual_fn
                kernel_kwargs = {}
            # #146: hand the driver the manifold spec (None on the scalar
            # path) so its legacy-path unflatten reshapes ambient blocks.
            if _driver_accepts_manifold_spec:
                kernel_kwargs["manifold_spec"] = unflatten_spec
            if _driver_accepts_optimizer_spec:
                kernel_kwargs["optimizer_manifold_spec"] = manifold_spec
            (
                theta_hat_flat,
                optimizer_info,
                iterated_status,
            ) = cast(Any, weighting).outer_loop_driver(
                model,
                measure_call,
                covariance,
                theta_init_flat,
                treedef,
                make_residual_fn=lambda w: _make_residual_fn(w, measure_call),
                cu_residual_fn=cu_residual_fn,
                apply_ridge=_apply_anchored,
                optimizer=optimizer,
                **kernel_kwargs,
            )
        elif dispatch_mode == "v2":
            # RiemannianOptimizer owns the flat<->pytree round-trip; it
            # takes the ORIGINAL pytree plus the manifold_spec. The
            # residual closure is the same flat-vector closure (scalar
            # leaves keep flat coords).
            if use_traced_path:
                theta_hat_pytree, optimizer_info = cast(Any, optimizer)(
                    _residual_kernel,
                    theta_init_call,
                    manifold_spec,
                    args=measure_call,
                )
            else:
                theta_hat_pytree, optimizer_info = cast(Any, optimizer)(
                    residual_fn, theta_init_call, manifold_spec
                )
            # Manifold-aware flatten of the recovered pytree: the v1
            # 2-tuple raises on non-scalar ManifoldLeaf blocks (R19).
            theta_hat_flat, _, _ = params_mod.flatten_params_with_spec(theta_hat_pytree)
        elif use_traced_path:
            # #124: the measure rides optimistix's native ``args``
            # channel; the kernel's stable identity is the trace key.
            theta_hat_flat, optimizer_info = cast(Any, optimizer)(
                _residual_kernel, theta_init_flat, args=measure_call
            )
        else:
            # dispatch_mode == "v1" guarantees a v1-style Optimizer here;
            # mypy cannot see the _resolve_optimizer narrowing, so mirror
            # the v2 branch's cast (#122).
            theta_hat_flat, optimizer_info = cast(Any, optimizer)(
                residual_fn, theta_init_flat
            )

        theta_hat = params_mod.unflatten_params(
            theta_hat_flat, treedef, manifold_spec=unflatten_spec
        )

        (
            _sigma_theta_arr,
            V_star_hat,
            J_stat,
            kappa_V,
            tau_hat,
            info_matrix,
            m_hat,
            L,
            y_hat,
            G_hat,
            V_hat,
            cholesky_pivot_min,
            final_gradient_norm,
            _j_pvalue,
            _j_pvalue_adjusted,
            sigma_meat_indefinite,
            v_star_indefinite,
            moment_jacobian,
            weighting_matrix_arr,
            gradient_vec,
        ) = (
            # The outer-loop args branch (#124 PR B) uses the SAME
            # traced inference kernel as the single-solve path: the
            # post-optimum block is weighting-agnostic (it evaluates the
            # factory weighting's CU-fallback residual, matching the
            # pre-#124 closure behaviour), so the gate is just
            # same-class measure + the factory-static conditions.
            _inference_kernel_jit(theta_hat_flat, measure_call)
            if (use_traced_path or use_outer_args)
            # non-None on every non-traced branch; mypy cannot see the
            # use_traced_path coupling (#124).
            else cast(Any, compute_inference_jit)(theta_hat_flat)
        )

        # The moment axis sizes the labelled per-moment diagnostics
        # (``N_j`` / ``moment_residual``). The parameter/covariance axes that
        # used to label ``Sigma_theta`` / ``V_X`` moved to the AsymptoticLaw
        # with the covariance itself (the OptimizationResult/EstimatorLaw split).
        Moments = axes_mod.moments_axis(M)

        binding_ridge = _binding_ridge(regularization, tau_hat)

        # #138: warn LOUDLY at the eager boundary when the sandwich meat
        # was indefinite (NaN SEs ahead). Under jit/vmap the flag is a
        # tracer; it still rides Diagnostics for traced consumers.
        try:
            if bool(sigma_meat_indefinite):
                import warnings as _warnings

                _warnings.warn(
                    "Sigma_theta has negative diagonal entries: the raw "
                    "V(theta_hat) used as the sandwich meat is indefinite "
                    "(the binding-ridge regime; #111/#133/#138). The "
                    "affected standard errors are NaN by design -- use "
                    "cluster_bootstrap / moment_wild_bootstrap for "
                    "inference here, and treat the analytic SEs as "
                    "unavailable rather than zero.",
                    UserWarning,
                    stacklevel=2,
                )
        except (jax.errors.TracerBoolConversionError, TypeError):
            pass

        # Regulariser-saturation guard: warn LOUDLY at the eager boundary
        # when the FINAL regularised V* is not PD (the diagonal-ridge
        # family could not repair V; the tau bisection saturated). Under
        # jit/vmap the flag is a tracer; it still rides Diagnostics.
        try:
            if bool(v_star_indefinite):
                import warnings as _warnings

                _warnings.warn(
                    "The regularised covariance V* at theta_hat is not "
                    "positive-definite: DiagonalTikhonov's diagonal-ridge "
                    "family could not repair V and the tau bisection "
                    "saturated at its upper bound. cholesky(V*) returns "
                    "NaN by design, so the criterion, J_stat and the "
                    "standard errors are expected NaN. Inspect "
                    "result.diagnostics.N_j (an all-zero-support moment "
                    "coordinate is the common cause) and "
                    "result.diagnostics.tau_realised.",
                    UserWarning,
                    stacklevel=2,
                )
        except (jax.errors.TracerBoolConversionError, TypeError):
            pass

        if penalty is None:
            final_objective_data = J_stat
            final_objective_full = J_stat
            penalty_hessian = None
        else:
            p_hat = penalty.penalty(theta_hat)
            final_objective_data = J_stat
            final_objective_full = J_stat + p_hat

            def _p_flat(tf: Float[Array, " K"]) -> Float[Array, ""]:
                return penalty.penalty(
                    params_mod.unflatten_params(
                        tf, treedef, manifold_spec=unflatten_spec
                    )
                )

            penalty_hessian = jax.hessian(_p_flat)(theta_hat_flat)

        N_j_arr = _effective_n_per_moment(measure_call, theta_hat, M)
        # #20: ``exclude_gauge`` is the quotient condition number -- the
        # gauge zeros (``total_gauge_dim`` of them, exact by
        # construction) are dropped BY COUNT, the same rule as the
        # pinv_eigvalrule Sigma_theta bread above. Note the diagnostic
        # rebuilds the info matrix from the AMBIENT Jacobian ``G_hat``
        # with Lambda = (V*)^{-1}: for a gauge-invariant model the
        # ambient G annihilates the vertical directions too, so its
        # spectrum carries the same ``total_gauge_dim`` near-zeros as
        # the horizontal-projected bread.
        cond_info = compute_cond_info(
            G_hat,
            V_star_hat,
            penalty_hessian=penalty_hessian,
            gauge_nullspace_dim=manifold_spec.total_gauge_dim,
        )

        optimizer_health = build_optimizer_health(
            optimizer_info=optimizer_info,
            final_gradient_norm=final_gradient_norm,
        )

        diagnostics = build_diagnostics(
            tau_realised=tau_hat,
            kappa_V=kappa_V,
            binding_ridge=binding_ridge,
            cholesky_pivot_min=cholesky_pivot_min,
            final_objective=J_stat,
            final_objective_data=final_objective_data,
            final_objective_full=final_objective_full,
            final_gradient_norm=final_gradient_norm,
            N_j_array=N_j_arr,
            moment_residual_array=m_hat,
            moments_axis=Moments,
            optimizer_info=optimizer_info,
            cond_info=cond_info,
            optimizer_health=optimizer_health,
            gauge_nullspace_dim=manifold_spec.total_gauge_dim,
            sigma_meat_indefinite=sigma_meat_indefinite,
            v_star_indefinite=v_star_indefinite,
            tau_saturated=tau_saturated_anchor,
            iterated_status=iterated_status,
        )

        # #78: prefer the optimiser's REAL traced ``done`` flag when the
        # backend supplies it (the Riemannian-LM path). ``done`` is True
        # only when the while_loop exited on a convergence criterion --- it
        # is False when ``max_steps`` was hit --- so it does NOT suffer the
        # ``status == "traced"`` always-converged hazard under jit. Backends
        # that omit it (``done is None``: optimistix / scipy / iterated)
        # keep the original status-string semantics unchanged (no v1
        # regression). When ``done`` is a traced array under an outer jit,
        # ``converged`` rides as a traced bool just as ``optimizer_info``
        # already did.
        done_flag = getattr(optimizer_info, "done", None)
        if done_flag is None:
            converged: Any = optimizer_info.status in ("converged", "traced")
        else:
            converged = jnp.asarray(done_flag)
            try:
                converged = bool(converged)
            except (jax.errors.TracerBoolConversionError, TypeError):
                pass
        iterations = optimizer_info.steps
        if iterated_status in ("max_iterations", "inner_non_convergence"):
            converged = False
        elif iterated_status == "fixed_schedule_complete":
            # #201: a fixed-k schedule (``weighting_tol=None``) runs
            # exactly ``weighting_iterations`` V-refreshes by
            # construction -- exhausting the schedule is completion, not
            # a tolerance miss. The driver returns this status only when
            # every inner Fixed-weight solve certified convergence
            # (inner failure dominates as ``"inner_non_convergence"``
            # above), so ``converged`` reflects the inner solves alone.
            converged = True

        result_labels = label_context
        current_labels = getattr(measure_call, "labels", None)
        if isinstance(current_labels, labels_mod.LabelContext):
            result_labels = dataclasses.replace(
                label_context,
                variable_names=current_labels.variable_names,
                obs_name=current_labels.obs_name,
                variable_axis_names=current_labels.variable_axis_names,
            )
        return OptimizationResult(
            theta_hat=theta_hat,
            objective_value=J_stat,
            gradient=gradient_vec,
            moment_jacobian=moment_jacobian,
            gn_hessian=info_matrix,
            weighting_matrix=weighting_matrix_arr,
            moment_covariance=V_hat,
            n_overid=J_dof,
            converged=converged,
            iterations=iterations,
            theta_init=theta_init_call,
            measure=measure_call,
            covariance=covariance,
            weighting=weighting,
            regularization=regularization,
            diagnostics=diagnostics,
            labels=result_labels,
            # ``unflatten_spec`` is the manifold_spec for the manifold-aware
            # (v2) path and ``None`` for v1 / all-scalar trees (set above
            # alongside the treedef). Threading it onto the result drives the
            # Phase-5 readout: ``components()``, the law's manifold-aware
            # ``coef_table`` flatten, and positional tangent labels. For v1
            # it is ``None`` so every result-path branch is bitwise (R5/R10/R28).
            manifold_spec=unflatten_spec,
        )

    # #142: expose the construction kwargs on the returned callable so
    # emu_gmm.studies.replicate(anchor_per_rep=True) can run the bare
    # estimate() path per replicate -- the anchor-once-then-freeze tau
    # policy (commitment 3) is per-FIT semantics, and this factory
    # freezes the TEMPLATE measure's anchor (tau and native diagonal mode) across
    # every subsequent call. An additive function attribute (the #139
    # fix's function-attribute pattern); the values are the RESOLVED
    # strategies (defaults applied, optimiser dispatched), so a per-rep
    # rebuild reproduces this factory's configuration exactly.
    _run._emu_gmm_factory_spec = {  # type: ignore[attr-defined]
        "model": model,
        "covariance": covariance,
        "weighting": weighting,
        "regularization": regularization,
        "optimizer": optimizer,
        "penalty": penalty,
        "moment_names": moment_names,
        "jacobian_memory": jacobian_memory,
    }
    return _run


def estimate(
    model: StructuralModel,
    measure: Measure,
    *,
    covariance: CovarianceStrategy,
    weighting: WeightingStrategy | None = None,
    regularization: RegularizationStrategy | None = None,
    optimizer: Optimizer | RiemannianOptimizer | None = None,
    parameters: Any = None,
    theta_init: Any = _THETA_INIT_UNSET,
    moment_names: tuple[str, ...] | None = None,
    penalty: PenaltyStrategy | None = None,
    linear: bool = False,
    jacobian_memory: str = "default",
) -> OptimizationResult:
    """Estimate :math:`\\hat\\theta` by minimising
    :math:`Q_\\mu(\\theta) = \\| L_\\mu(\\theta)^{-1}\\, \\mathbb{E}_\\mu[\\psi(\\cdot,\\theta)] \\|^2`.

    Builds and immediately invokes an estimator using the shared factory
    implementation. Native manifold solves retain their historical one-shot
    closure route; :func:`build_estimator` additionally enables traced-data
    reuse. Compilation routes can round differently near unstable boundaries.
    Bitwise-equivalent to the v1 implementation for one-shot callers;
    callers that estimate the same model on many ``(theta_init,
    measure)`` pairs should prefer :func:`build_estimator` so the JIT
    cost is paid only once.

    Parameters
    ----------
    model : :data:`StructuralModel`
        Per-observation residual function ``psi(x, theta) -> (M,) array``.
        May return a :class:`haliax.NamedArray` to communicate moment labels.
    measure : :class:`Measure`
        Integration operator: ``SyntheticMeasure``, ``EmpiricalMeasure``,
        or ``AnalyticalMeasure``.
    covariance : :class:`CovarianceStrategy`
        Constructor for :math:`V_\\mu(\\theta)`.
    weighting : :class:`WeightingStrategy`, optional
        Defaults to :class:`emu_gmm.weighting.ContinuouslyUpdated`.
    regularization : :class:`RegularizationStrategy`, optional
        Defaults to :class:`emu_gmm.regularization.DiagonalTikhonov` with
        the framework defaults (``kappa_target = 1e6``).
    optimizer : :class:`Optimizer`, optional
        Defaults to :func:`emu_gmm.optimizer.optimistix_lm` with default
        tolerances.
    parameters
        Polymorphic starting point (#107). Accepts:

        * a :class:`~emu_gmm.parameter_space.ParameterSpace` **subclass**
          (a class) --- the estimator calls ``.point()`` to materialise the
          per-field default start;
        * a :class:`~emu_gmm.parameter_space.ParameterSpace` **instance**
          (e.g. ``Normal.point()`` / ``Normal.point(seed)``) --- used
          directly;
        * any existing ``theta_init`` PyTree (a ``@jdc.pytree_dataclass`` of
          ``ManifoldLeaf`` / scalar fields), or a warm start
          ``prev_result.theta`` / ``prev_result.theta_hat``.

        Exactly one of ``parameters`` and ``theta_init`` may be supplied;
        passing both is an error. ``parameters`` supersedes ``theta_init``.
    theta_init
        **Deprecated alias for** ``parameters`` (bitwise-identical
        behaviour; retained for back-compat). Starting parameters as a
        ``@jdc.pytree_dataclass``. Scalar (0-d)
        fields are estimated on the (Euclidean) real line as in v1. **The
        parameter geometry is declared here, not via an ``estimate()``
        argument:** a non-scalar or constrained leaf is expressed by wrapping
        its array in ``ManifoldLeaf(array, manifold)`` (e.g.
        ``ManifoldLeaf(A, PSDFixedRank(n, K))`` for a rank-``K`` PSD block,
        ``ManifoldLeaf(v, Euclidean(d))`` for a vector). A tree containing any
        such leaf auto-routes to ``RiemannianLM`` and yields gauge-aware
        inference; mix scalar and ``ManifoldLeaf`` fields freely (the product
        geometry is the pytree itself). The user's dataclass type is preserved
        in the returned ``EstimationResult.theta_hat``.
    moment_names : tuple of str, optional
        Override for moment labels. Precedence: model-return NamedArray
        > this kwarg > positional ``("m_0", "m_1", ...)``.
    penalty : :class:`PenaltyStrategy`, optional
        In-objective parameter penalty. When supplied, the criterion
        becomes :math:`Q_{\\mu,\\mathrm{pen}}(\\theta) = Q_\\mu(\\theta) +
        p(\\theta)`. If the strategy exposes ``residuals(theta)``, those
        rows are appended directly, retaining their Gauss--Newton curvature
        (as in ``ResidualPenalty``). Scalar-only strategies retain the
        :math:`\\sqrt{p(\\theta)+10^{-30}}` fallback.
        Penalty rows do not enter moment counts, covariance or the J statistic.
        ``penalty=None`` preserves v1 behaviour bitwise.
    linear : bool, optional
        Assert that the **whitened** moment condition is affine in
        :math:`\\theta`, so the least-squares minimiser is reached in a single
        exact Gauss--Newton step and the iterative optimiser is skipped
        (``optimizer`` is wrapped in
        :func:`emu_gmm.optimizer.linear_solver` with ``verify=False``). This is
        the closed-form path for linear-IV / OLS / 2SLS-style moments, and it is
        the form that also wins under ``vmap`` / ``replicate`` (unlike the
        certified path, whose ``lax.cond`` degrades to a two-branch ``select``
        under a batch axis). Default ``False``.

        The step is taken **unchecked** --- ``linear=True`` trusts the caller's
        affinity assertion, exactly like passing
        ``optimizer=linear_solver(verify=False)`` by hand (the two detectable
        ways the assertion can fail are refused loudly, though): it requires
        **Euclidean** parameters (a manifold leaf raises :class:`TypeError`) and
        a **:math:`\\theta`-independent weight** --- ``weighting=Fixed(V0=V0)``,
        ``Identity()``, or ``IteratedWeighting()``, **not** the default
        ``ContinuouslyUpdated`` (which can make even a linear moment nonlinear
        and so raises :class:`ValueError`, also when
        ``linear_solver(verify=False)`` is passed explicitly, with or without
        ``linear=True``). It wraps v1 optimisers only: a
        ``RiemannianOptimizer`` raises :class:`TypeError` even on all-Euclidean
        parameters, where ``optimizer`` can simply be omitted. Any in-objective
        ``penalty`` must have affine residuals in :math:`\\theta` (for example,
        a ridge expressed with ``ResidualPenalty``). If you want the step *verified*
        --- taken only when a first-order
        certificate holds, with a fall-back iterative solve otherwise --- pass
        ``optimizer=linear_solver(verify=True)`` instead of ``linear=True``.
    jacobian_memory : {"default", "bounded"}
        Opt into bounded-tangent Jacobian work in the solve and inference.
        The default remains the existing QR / forward-mode behavior.

    Returns
    -------
    :class:`EstimationResult`
    """
    # One-time at-risk-host warning before the first compile (#115).
    maybe_warn_cpu_oversubscription()
    # Resolve once here so the same concrete start is used both to build the
    # estimator and to invoke it (the run() call needs a concrete PyTree, not
    # a ParameterSpace class). Pure Python; runs before any tracing (#107).
    resolved_theta = _resolve_parameters(parameters, theta_init)
    run = _build_estimator(
        model,
        measure=measure,
        covariance=covariance,
        weighting=weighting,
        regularization=regularization,
        optimizer=optimizer,
        parameters=resolved_theta,
        moment_names=moment_names,
        penalty=penalty,
        linear=linear,
        jacobian_memory=jacobian_memory,
        native_manifold_args=False,
    )
    return run(resolved_theta, measure)


__all__ = ["estimate", "build_estimator"]
