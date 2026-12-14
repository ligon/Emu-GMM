"""Optimiser adapters for the framework's :class:`~emu_gmm.types.Optimizer`
protocol.

Two factories are provided:

- :func:`optimistix_lm` --- wraps :class:`optimistix.LevenbergMarquardt`
  and :func:`optimistix.least_squares`. The default for v1: JAX-native,
  JIT-pure, ``vmap``-able, and traceable through ``jax.grad`` for
  meta-level differentiation.
- :func:`scipy_lm` --- wraps :func:`scipy.optimize.least_squares` with
  ``method='lm'``. A non-JIT-pure fallback that converts JAX arrays to
  NumPy at the Python/SciPy boundary. Useful for diagnosing optimistix
  convergence problems, but **not** ``jit`` / ``vmap`` compatible because
  SciPy's solver loop lives in interpreted Python.

Both factories return callable instances satisfying the runtime-checkable
:class:`~emu_gmm.types.Optimizer` protocol. Each call returns
``(theta_opt, OptimizerInfo)`` where ``OptimizerInfo`` carries the step
count, a normalised status string, the final objective
:math:`\\tfrac{1}{2}\\lVert r(\\theta_{\\mathrm{opt}})\\rVert^2`, and the
backend identifier.

See ``docs/api-sketch.org`` Section 3 (/Optimizer/) and
``docs/implementation-plan.org`` Section 6 (/Phase 4/) for the
architectural context.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import lineax as lx
import numpy as np
import optimistix as optx
import scipy.optimize as so
from jaxtyping import Array, Float

from emu_gmm._internal.fn_cache import FunctionKeyedCache
from emu_gmm._internal.jacobian import columnwise_jacobian
from emu_gmm.types import OptimizerInfo

# Per-function cache mapping a user ``residual_fn`` to its optimistix
# ``fn(y, args)`` wrapper. Caching the wrapper is what gives
# :func:`build_estimator` its second-call no-retrace property:
# optimistix's internal pjit cache keys on the wrapper's identity, so
# rebuilding ``fn`` on each call would miss the cache every time even
# when ``residual_fn`` itself is unchanged.
#
# #139: the wrapper closes over ``residual_fn``, so the original
# id()-keyed module dict could never evict (the weakref.finalize was
# dead code -- the cached value kept the key alive; append-only cache).
# The wrapper now rides as an attribute ON ``residual_fn`` itself, so it
# dies with the function it is derived from, and object-identity keying
# forecloses the id-recycling stale-hit hazard the old design risked.
# See ``_internal/fn_cache.py`` for the full design rationale.
_OPTIMISTIX_FN_CACHE = FunctionKeyedCache("_emu_gmm_optimistix_fn")


def _optimistix_wrap(
    residual_fn: Callable[[Float[Array, " K"]], Float[Array, " M"]],
) -> Callable[[Float[Array, " K"], Any], Float[Array, " M"]]:
    """Return a memoised optimistix ``fn(y, args)`` wrapper for ``residual_fn``.

    Optimistix expects two-argument ``fn(y, args)``. We supply a thin
    wrapper that ignores ``args`` and forwards to the user's
    one-argument residual. Building the wrapper afresh on every solver
    invocation defeats optimistix's pjit cache (the cache keys on
    closure identity); memoising per ``residual_fn`` object keeps the
    wrapper identity stable so the second call hits the cache.
    """

    def build() -> Callable[[Float[Array, " K"], Any], Float[Array, " M"]]:
        def fn(y: Float[Array, " K"], args: Any) -> Float[Array, " M"]:
            return residual_fn(y)

        return fn

    return _OPTIMISTIX_FN_CACHE.get_or_build(residual_fn, build)


# Memoised ``jax.jit(fn)`` wrappers for the #124 args-path final-objective
# evaluation, keyed per ``fn`` object exactly like ``_OPTIMISTIX_FN_CACHE``
# (and sharing its #139 redesign -- the jitted wrapper retains ``fn``, so
# the old id()-keyed dict was likewise append-only).
# Rationale: after the solve we recompute ``r = fn(theta_opt, args)`` for
# ``final_objective``; an EAGER call re-traces the kernel's vmap(psi) on
# every invocation (one stray trace per replicate -- measured by the PR A
# retrace-count gate), while ``jax.jit`` built fresh per call owns a fresh
# cache and is no better. One memoised wrapper per kernel identity makes
# the evaluation hit the same compiled trace across replicates.
_JITTED_FN_CACHE = FunctionKeyedCache("_emu_gmm_jitted_fn")


def _jitted_fn(fn: Callable[..., Any]) -> Callable[..., Any]:
    wrapped: Callable[..., Any] = _JITTED_FN_CACHE.get_or_build(fn, lambda: jax.jit(fn))
    return wrapped


def _supports_args(optimizer: Any) -> bool:
    """True iff ``optimizer.__call__`` accepts the optional ``args`` channel.

    The #124 kernel path threads the measure through ``args``;
    third-party optimisers written to the v1 two-argument protocol are
    detected here and served by partial application instead (the same
    signature-probe pattern as the estimator's RiemannianOptimizer
    dispatch).
    """
    import inspect

    try:
        sig = inspect.signature(optimizer.__call__)
    except (TypeError, ValueError):
        return False
    p = sig.parameters.get("args")
    if p is None:
        # A third-party optimiser can accept args=... through **kwargs
        # without declaring a named parameter.
        return any(
            param.kind is inspect.Parameter.VAR_KEYWORD
            for param in sig.parameters.values()
        )
    # Audit L3: a name-only check misroutes a v1-valid
    # ``def __call__(self, residual_fn, theta_init, *args)`` onto the
    # kernel path (VAR_POSITIONAL "args" cannot receive a keyword) and
    # the call crashes deep inside the solve. Require a parameter that
    # can actually accept ``args=...`` as a keyword.
    return p.kind in (
        inspect.Parameter.KEYWORD_ONLY,
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
        inspect.Parameter.VAR_KEYWORD,
    )


def _takes_manifold_spec(optimizer: Any) -> bool:
    """True iff ``optimizer.__call__`` accepts a ``manifold_spec`` argument.

    The distinguishing surface between a v1 :class:`~emu_gmm.types.Optimizer`
    (``__call__(residual_fn, theta_init)``) and a v2
    :class:`~emu_gmm.manifolds.optimizer.RiemannianOptimizer`
    (``__call__(residual_fn, theta_init, manifold_spec)``). This is the
    single source of truth for the duck-typed Riemannian dispatch used by
    both :mod:`emu_gmm.estimator` (``_is_riemannian_optimizer``) and
    :mod:`emu_gmm.weighting` (the iterated outer loop's inner solve); it
    lives here -- a module both already import -- so ``weighting`` need not
    import ``estimator`` (which would be a circular dependency).
    """
    import inspect

    try:
        sig = inspect.signature(optimizer.__call__)
    except (TypeError, ValueError):
        return False
    return "manifold_spec" in sig.parameters


# ---------------------------------------------------------------------------
# Optimistix adapter
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class _OptimistixLM:
    """Callable adapter around :class:`optimistix.LevenbergMarquardt`.

    Instances satisfy the :class:`~emu_gmm.types.Optimizer` protocol.
    Construction is cheap; the underlying solver is rebuilt on each call
    so the dataclass remains hashable and ``jit``-friendly.
    """

    rtol: float
    atol: float
    max_steps: int
    jacobian_memory: str = "default"

    def __call__(
        self,
        residual_fn: Callable[..., Float[Array, " M"]],
        theta_init: Float[Array, " K"],
        *,
        args: Any = None,
    ) -> tuple[Float[Array, " K"], OptimizerInfo]:
        """Solve ``min_theta || residual_fn(theta) ||^2`` via LM.

        Parameters
        ----------
        residual_fn
            With ``args is None`` (the v1 contract): maps a flat 1-D
            parameter array of length ``K`` to a flat residual vector of
            length ``M``. With ``args`` supplied (#124): a two-argument
            kernel ``residual_fn(theta, args)`` --- exactly optimistix's
            own ``fn(y, args)`` convention --- where ``args`` is an
            arbitrary traced pytree (e.g. an ``EmpiricalMeasure``).
            Must be JAX-traceable.
        theta_init
            Initial parameter guess, a 1-D JAX array of length ``K``.
        args
            Optional traced pytree threaded through optimistix's native
            ``args`` channel (#124). Because the kernel's *identity* is
            stable across calls while ``args`` carries the data,
            same-structure ``args`` values reuse one trace --- the
            property the repeated-estimation path relies on.

        Returns
        -------
        theta_opt : (K,) jax array
            The minimiser estimate.
        info : OptimizerInfo
            ``steps`` from optimistix's ``Solution.stats["num_steps"]``,
            ``status`` translated from ``Solution.result``,
            ``final_objective`` recomputed at ``theta_opt``, and
            ``done`` --- the REAL traced convergence flag
            ``sol.result == RESULTS.successful`` (#78 extension to this
            backend; previously ``None`` here, forcing the status-string
            fallback that is unreliable under jit).
        """
        if self.jacobian_memory == "bounded":
            solver: optx.LevenbergMarquardt = optx.LevenbergMarquardt(
                rtol=self.rtol,
                atol=self.atol,
                linear_solver=lx.LSMR(rtol=self.rtol, atol=self.atol),
            )
        else:
            solver = optx.LevenbergMarquardt(rtol=self.rtol, atol=self.atol)

        if args is None:
            # v1 path: ``fn`` is a memoised wrapper around the one-arg
            # ``residual_fn``: see :func:`_optimistix_wrap`. Optimistix's
            # internal pjit cache keys on the wrapper's identity;
            # memoising keeps the cache warm across calls with the same
            # residual closure.
            fn = _optimistix_wrap(residual_fn)
        else:
            # #124 path: the caller's kernel already has optimistix's
            # two-argument shape; use it DIRECTLY so its identity is the
            # cache key and fresh same-structure ``args`` hit the
            # existing trace. (The id-keyed wrapper cache above is
            # unnecessary here and would add nothing.)
            fn = residual_fn

        sol: optx.Solution = optx.least_squares(
            fn,
            solver,
            theta_init,
            args=args,
            max_steps=self.max_steps,
            throw=False,
        )

        theta_opt = sol.value
        # Under jit, ``sol.stats["num_steps"]`` and ``final_objective``
        # remain traced JAX scalars; the dataclass field annotations
        # (``int``, ``float``) are nominal --- they describe the eager
        # contract, not the traced one.
        steps = sol.stats["num_steps"]
        status = _optimistix_status(sol.result)
        # Traced convergence flag: a 0-d bool, concrete eagerly and a
        # tracer under jit (where the status string degrades to
        # "traced"). Equinox's RESULTS enumeration defines == to be
        # trace-safe.
        done = sol.result == optx.RESULTS.successful

        if args is None:
            r = residual_fn(theta_opt)
        else:
            # Memoised jit so this post-solve evaluation reuses one trace
            # across replicates instead of re-tracing vmap(psi) eagerly
            # on every call (see _JITTED_FN_CACHE).
            r = _jitted_fn(residual_fn)(theta_opt, args)
        final_objective = 0.5 * jnp.sum(r * r)

        info = OptimizerInfo(
            steps=steps,
            final_objective=final_objective,
            status=status,
            backend="optimistix",
            done=done,
        )
        return theta_opt, info


def optimistix_lm(
    rtol: float = 1e-8,
    atol: float = 1e-8,
    max_steps: int = 200,
    *,
    jacobian_memory: str = "default",
) -> _OptimistixLM:
    """Build an optimistix Levenberg--Marquardt optimiser.

    Parameters
    ----------
    rtol, atol
        Relative and absolute tolerances passed to
        :class:`optimistix.LevenbergMarquardt`.
    max_steps
        Maximum number of LM iterations. If reached without convergence
        the returned :class:`~emu_gmm.types.OptimizerInfo` has
        ``status="max_iterations"``.
    jacobian_memory : {"default", "bounded"}
        ``"bounded"`` uses a matrix-free LSMR solve instead of QR. This
        avoids materializing all residual tangents together at each step.
        For an :func:`emu_gmm.estimate` call, set its ``jacobian_memory``
        argument too so the postfit moment Jacobian uses bounded work.

    Returns
    -------
    optimiser
        A callable satisfying the :class:`~emu_gmm.types.Optimizer`
        protocol. ``jit`` / ``vmap`` compatible.
    """
    if jacobian_memory not in ("default", "bounded"):
        raise ValueError("jacobian_memory must be 'default' or 'bounded'")
    return _OptimistixLM(
        rtol=rtol,
        atol=atol,
        max_steps=max_steps,
        jacobian_memory=jacobian_memory,
    )


def _optimistix_status(result: Any) -> str:
    """Translate an :class:`optimistix.RESULTS` value to a status string.

    Returns ``"converged"`` for a successful solve,
    ``"max_iterations"`` if the maximum step count was hit, and
    ``"diverged"`` for anything else (singular Hessian, breakdown,
    non-finite iterates, ...).

    Under ``jax.jit`` tracing the result code is a JAX tracer rather
    than a concrete value, so the eager Python branches cannot fire.
    In that case the status is reported as ``"traced"``; users who need
    the concrete status should inspect ``info.status`` outside of
    ``jit``, or rely on ``info.final_objective`` (which is JIT-pure).
    """
    if hasattr(result, "is_traced") and result.is_traced():
        return "traced"
    if result == optx.RESULTS.successful:
        return "converged"
    if result == optx.RESULTS.nonlinear_max_steps_reached:
        return "max_iterations"
    return "diverged"


# ---------------------------------------------------------------------------
# SciPy adapter
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class _ScipyLM:
    """Callable adapter around :func:`scipy.optimize.least_squares`.

    Performs the JAX <-> NumPy boundary conversion inside ``__call__``.
    Not ``jit`` / ``vmap`` compatible: the optimiser loop runs in
    interpreted Python via SciPy and cannot be traced by JAX. Suitable
    for diagnosing optimistix convergence trouble at the eager-call
    site, not as a default in compiled pipelines.
    """

    # Keyword arguments forwarded to scipy.optimize.least_squares. Stored
    # as a tuple of (key, value) pairs so the dataclass stays hashable.
    options: tuple[tuple[str, Any], ...]

    def __call__(
        self,
        residual_fn: Callable[..., Float[Array, " M"]],
        theta_init: Float[Array, " K"],
        *,
        args: Any = None,
    ) -> tuple[Float[Array, " K"], OptimizerInfo]:
        """Solve ``min_theta || residual_fn(theta) ||^2`` via SciPy LM.

        Converts ``theta_init`` to NumPy on entry; wraps ``residual_fn``
        in a JAX <-> NumPy adapter; converts the returned solution back
        to JAX arrays. With ``args`` supplied (#124), ``residual_fn`` is
        the two-argument kernel and ``args`` is bound by partial
        application --- the SciPy loop is interpreted Python either way,
        but a jitted kernel's cache is keyed on the kernel's stable
        identity, so per-evaluation calls hit the same trace across
        repeated fits.
        """

        def np_residual(x: np.ndarray) -> np.ndarray:
            if args is None:
                return np.asarray(residual_fn(jnp.asarray(x)))
            return np.asarray(residual_fn(jnp.asarray(x), args))

        x0 = np.asarray(theta_init)
        kwargs = dict(self.options)
        result = so.least_squares(np_residual, x0, method="lm", **kwargs)

        theta_opt = jnp.asarray(result.x)

        status = _scipy_status(int(result.status))

        # scipy returns cost = 0.5 * sum(residual**2); use that directly
        # when present, otherwise recompute.
        if hasattr(result, "cost") and result.cost is not None:
            final_objective = float(result.cost)
        else:
            r = np.asarray(result.fun)
            final_objective = float(0.5 * np.sum(r * r))

        # scipy reports nfev (function evaluations). LM uses nfev as a
        # proxy for the iteration count; njev is unset for method='lm'.
        steps = int(result.nfev)

        info = OptimizerInfo(
            steps=steps,
            final_objective=final_objective,
            status=status,
            backend="scipy",
        )
        return theta_opt, info


def scipy_lm(**kw: Any) -> _ScipyLM:
    """Build a SciPy Levenberg--Marquardt optimiser.

    Parameters
    ----------
    **kw
        Keyword arguments forwarded to
        :func:`scipy.optimize.least_squares`. The ``method='lm'`` choice
        is always supplied by the adapter and must not be overridden.

    Returns
    -------
    optimiser
        A callable satisfying the :class:`~emu_gmm.types.Optimizer`
        protocol. **Not** ``jit`` / ``vmap`` compatible because the
        SciPy solver loop runs in interpreted Python.
    """
    if "method" in kw:
        raise ValueError(
            "scipy_lm always uses method='lm'; do not pass 'method' through **kw"
        )
    return _ScipyLM(options=tuple(kw.items()))


def _scipy_status(code: int) -> str:
    """Translate a SciPy ``least_squares`` status code to a string.

    SciPy convention (see :func:`scipy.optimize.least_squares` docs):
    negative codes indicate improper input or divergence, ``0`` means
    the maximum number of function evaluations was exceeded, positive
    codes indicate one of several convergence criteria was met.
    """
    if code == 0:
        return "max_iterations"
    if code > 0:
        return "converged"
    return "diverged"


# ---------------------------------------------------------------------------
# Linear (affine-in-theta) fast-path adapter
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class _LinearSolver:
    """Certificate-based fast path for affine-in-``theta`` residuals.

    When ``residual_fn`` is affine in ``theta`` --- i.e. the structural
    moment is linear in the parameters and the whitening does *not* make
    it non-affine (so ``weighting=Identity()`` or ``Fixed(...)``, **not**
    ``ContinuouslyUpdated``) --- the least-squares minimiser is reached in
    a single Gauss--Newton step. This adapter takes that step and then
    *certifies* it by checking the first-order optimality condition at the
    candidate, rather than trying to *detect* affinity structurally
    (comparing Jacobians at two points is unsound: equal Jacobians at
    sampled points do not imply the function is affine --- e.g.
    ``cos(0) == cos(2*pi)``).

    The certificate is exact for an affine residual (the post-step
    gradient is zero up to round-off) and fails for a genuinely nonlinear
    one (a single Gauss--Newton step leaves the gradient at ``O(||g0||)``).
    On a failed certificate the call delegates *entirely* to the fallback
    optimiser and returns its ``(theta_opt, info)`` unchanged, so the
    reported ``backend`` reflects the fallback that actually solved the
    problem. The fallback is called through the v1 protocol
    ``(residual_fn, theta_init)``; :func:`linear_solver` refuses one that
    needs a ``manifold_spec`` (#269).

    Eagerly (the path :func:`emu_gmm.estimate` drives the optimiser
    through) the accept/reject is a concrete Python ``bool``: an accepted
    certificate returns the one-step solution with ``backend == "linear"``,
    a rejected one delegates and surfaces the fallback's info verbatim.

    Under :func:`jax.jit` ``theta_init`` is a tracer and the concrete branch
    is unavailable, so the dispatch uses :func:`jax.lax.cond`: the affine
    fast path *fires* under jit (the iterative fallback is compiled but only
    the taken branch runs), rather than always delegating. In the traced
    case ``backend`` is reported "linear" with ``steps`` distinguishing the
    path (``1`` = linear fast path; ``> 1`` = the fallback ran).

    .. note::
        ``vmap`` turns ``lax.cond`` into a ``select`` (both branches
        execute), so a vmapped call runs the fallback for every batch
        element regardless of the certificate --- correct, but no speed-up.
        For a vmapped Monte Carlo over a *known*-linear moment, prefer
        ``jax.jit`` + ``lax.scan`` (where the cond's untaken branch is
        skipped) over ``vmap``.

    Instances satisfy the :class:`~emu_gmm.types.Optimizer` protocol.
    """

    fallback: Any  # a v1 Optimizer; constructed in :func:`linear_solver`.
    tol: float
    verify: bool
    jacobian_memory: str = "default"

    def __call__(
        self,
        residual_fn: Callable[..., Float[Array, " M"]],
        theta_init: Float[Array, " K"],
        *,
        args: Any = None,
    ) -> tuple[Float[Array, " K"], OptimizerInfo]:
        """Solve ``min_theta || residual_fn(theta) ||^2`` via the fast path.

        Take one linear least-squares step from ``theta_init`` and accept
        it iff the first-order optimality certificate holds; otherwise
        delegate to :attr:`fallback`. When :attr:`verify` is ``False`` the
        step is taken *unconditionally* (the caller asserts affinity), with
        no certificate, no fallback, and no control flow.

        Parameters
        ----------
        residual_fn
            Maps a flat ``(K,)`` parameter array to a flat ``(M,)``
            residual. JAX-traceable.
        theta_init
            Initial parameter guess, a 1-D JAX array of length ``K``.

        Returns
        -------
        theta_opt : (K,) jax array
        info : OptimizerInfo
            ``backend == "linear"`` with ``steps == 1`` on an accepted
            certificate; otherwise the fallback's own ``info`` verbatim.
        """
        # #124: with ``args`` supplied, bind it once; the jacfwd / lstsq
        # algebra below is unchanged. The fallback receives ``args``
        # natively when it supports the channel (probed by signature),
        # else the bound closure.
        if args is None:
            rf = residual_fn
        else:

            def rf(th: Float[Array, " K"]) -> Float[Array, " M"]:
                return residual_fn(th, args)

        if not self.verify:
            # Caller asserts the residual is affine: take the one-step
            # Gauss--Newton solution UNCONDITIONALLY -- no certificate, no
            # fallback, no Python branch and no lax.cond. Being control-flow
            # free it vmaps as cleanly as it jits (the use case the certified
            # path cannot speed up under vmap). The caller owns correctness,
            # and ``status`` records the assertion. A positive objective
            # is possible even at an exact over-identified solution (#271).
            j0 = (
                columnwise_jacobian(rf, theta_init)
                if self.jacobian_memory == "bounded"
                else jax.jacfwd(rf)(theta_init)
            )  # (M, K)
            r0 = rf(theta_init)  # (M,)
            theta_hat = theta_init - jnp.linalg.lstsq(j0, r0, rcond=None)[0]
            r1 = rf(theta_hat)
            return theta_hat, OptimizerInfo(
                steps=1,
                final_objective=0.5 * jnp.sum(r1 * r1),
                status="converged",
                backend="linear",
            )

        # The Gauss--Newton candidate and its first-order optimality
        # certificate. All of this traces cleanly (jacfwd / lstsq / norms);
        # only the concrete accept/reject is eager-only.
        j0 = (
            columnwise_jacobian(rf, theta_init)
            if self.jacobian_memory == "bounded"
            else jax.jacfwd(rf)(theta_init)
        )  # (M, K)
        r0 = rf(theta_init)  # (M,)
        # One Gauss--Newton / linear least-squares step. Exact for an affine
        # residual in both the just-identified (M == K) and over-identified
        # (M > K) cases.
        delta = -jnp.linalg.lstsq(j0, r0, rcond=None)[0]
        theta_hat = theta_init + delta
        # Certify: g1 = J1' r1 vanishes for an affine residual; a single
        # Gauss--Newton step leaves it at O(||g0||) for a nonlinear one.
        j1 = (
            columnwise_jacobian(rf, theta_hat)
            if self.jacobian_memory == "bounded"
            else jax.jacfwd(rf)(theta_hat)
        )
        r1 = rf(theta_hat)
        g1_norm = jnp.linalg.norm(j1.T @ r1)
        g0_norm = jnp.linalg.norm(j0.T @ r0)
        accept = g1_norm <= self.tol * jnp.maximum(g0_norm, 1.0)
        final_objective = 0.5 * jnp.sum(r1 * r1)

        try:
            accept_concrete = bool(accept)
        except (
            jax.errors.TracerBoolConversionError,
            jax.errors.ConcretizationTypeError,
        ):
            accept_concrete = None

        if accept_concrete is True:
            # Eager, certificate holds: the exact one-step linear solution.
            return theta_hat, OptimizerInfo(
                steps=1,
                final_objective=final_objective,
                status="converged",
                backend="linear",
            )
        if accept_concrete is False:
            # Eager, certificate fails (genuinely nonlinear residual):
            # delegate, surfacing the fallback's own info verbatim.
            if args is not None and _supports_args(self.fallback):
                return self.fallback(residual_fn, theta_init, args=args)
            return self.fallback(rf, theta_init)

        # Traced (under jit / lax control flow): the concrete branch is
        # unavailable, so dispatch with ``lax.cond``. Both branches are
        # traced -- the fallback is *compiled* -- but only the taken branch
        # runs, so a genuinely affine residual takes the one-step linear path
        # with the iterative solve compiled-but-skipped. The OptimizerInfo is
        # rebuilt with a uniform static structure (``lax.cond`` requires both
        # branches to agree on it): ``backend`` is reported "linear" and
        # ``steps`` distinguishes the path (1 = linear; >1 = fallback ran).
        # A traced ``done`` flag (#78) is threaded through the cond so a
        # fallback that hit max_steps is NOT reported converged under jit.
        def _linear_branch(_: Any) -> tuple[Any, Any, Any, Any]:
            # The cond takes this branch only when ``accept`` is True: the
            # affine certificate held, so the one-step solution is converged.
            return (
                theta_hat,
                jnp.asarray(1, jnp.int32),
                final_objective,
                jnp.asarray(True),
            )

        def _fallback_branch(_: Any) -> tuple[Any, Any, Any, Any]:
            if args is not None and _supports_args(self.fallback):
                tf, finfo = self.fallback(residual_fn, theta_init, args=args)
            else:
                tf, finfo = self.fallback(rf, theta_init)
            # Propagate the fallback's REAL traced convergence flag when it
            # supplies one. Whether ``finfo.done is None`` is static --
            # decided in Python while tracing this branch -- as is
            # ``finfo.status`` (a static field), so the done-less case
            # preserves the v1 status-string semantics trace-safely.
            if finfo.done is not None:
                fallback_done = jnp.asarray(finfo.done, dtype=bool)
            else:
                fallback_done = jnp.asarray(finfo.status in ("converged", "traced"))
            return (
                tf,
                jnp.asarray(finfo.steps, jnp.int32),
                jnp.asarray(finfo.final_objective, theta_hat.dtype),
                fallback_done,
            )

        theta_opt, steps, fobj, done = jax.lax.cond(
            accept, _linear_branch, _fallback_branch, None
        )
        # ``status`` / ``backend`` are static fields and must be identical
        # across both cond branches, so they stay "converged" / "linear" for
        # structural uniformity ONLY. The traced ``done`` is the
        # authoritative convergence channel on this path: the estimator
        # prefers it over the status string (#78), so a fallback run that
        # failed to converge surfaces as ``converged=False`` despite the
        # static "converged" label.
        return theta_opt, OptimizerInfo(
            steps=steps,
            final_objective=fobj,
            status="converged",
            backend="linear",
            done=done,
        )


def linear_solver(
    *,
    fallback: Any = None,
    tol: float = 1e-7,
    verify: bool = True,
) -> _LinearSolver:
    """Build a linear fast-path optimiser for affine-in-``theta`` residuals.

    For an affine-in-``theta`` residual the least-squares minimiser is
    reached in one Gauss--Newton step. By default this optimiser takes that
    step and *certifies* it via the first-order optimality condition,
    delegating to ``fallback`` on a failed certificate. Continuously updated
    weighting can make the whitened residual nonlinear even for a linear model.

    Parameters
    ----------
    fallback : :class:`~emu_gmm.types.Optimizer`, optional
        Optimiser invoked when the certificate fails (a nonlinear residual,
        including the continuously-updated whitened moment). Reached eagerly
        by direct delegation and under :func:`jax.jit` via
        :func:`jax.lax.cond`. Defaults to :func:`optimistix_lm` with default
        tolerances. Unused (and not constructed) when ``verify=False``.

        Must satisfy the v1 protocol ``(residual_fn, theta_init)``:
        :func:`optimistix_lm`, :func:`scipy_lm` (eager only) or another
        :func:`linear_solver`. ``riemannian_lm`` and ``riemannian_tr`` also
        need a ``manifold_spec``, which the flat ``theta_init`` given to a
        fallback cannot supply, so with ``verify=True`` they raise
        :class:`TypeError` here (#269).
    tol : float, optional
        Certificate tolerance. The step is accepted iff
        ``||J1' r1|| <= tol * max(||J0' r0||, 1.0)``. Default ``1e-7``.
        Ignored when ``verify=False``.
    verify : bool, optional
        When ``True`` (default), certify the step and fall back on failure
        (safe; the certified path's ``vmap`` lowers ``lax.cond`` to a
        ``select`` so both branches run). When ``False``, the caller
        **asserts** the residual is affine and the one-step solution is
        taken *unconditionally* --- no certificate, no fallback, no control
        flow. This is the variant to use inside a ``vmap`` / ``lax.scan``
        Monte Carlo over a *known*-linear moment: it is exact for an affine
        residual and vmaps with no wasted fallback work. The unchecked step
        reports ``"converged"`` even if it missed the optimum. With ``Fixed``
        or ``Identity`` weighting, inspect ``diagnostics.final_gradient_norm``
        for stationarity. With ``IteratedWeighting`` this diagnostic uses the
        CU residual and can be nonzero after a correct inner solve.
        An over-identified model can have a positive ``final_objective`` at
        its minimum. Both :func:`emu_gmm.estimate` and
        :func:`emu_gmm.build_estimator` reject ``verify=False`` with
        ``ContinuouslyUpdated`` weighting (#271).

    Returns
    -------
    optimiser
        A callable satisfying the :class:`~emu_gmm.types.Optimizer`
        protocol. Jit-safe; with ``verify=True`` the affine fast path fires
        under :func:`jax.jit` via :func:`jax.lax.cond` (see
        :class:`_LinearSolver` for the ``vmap`` caveat), and with
        ``verify=False`` it is control-flow free and so vmaps cleanly.

    Raises
    ------
    TypeError
        If ``verify=True`` and ``fallback`` is a ``RiemannianOptimizer``.
    """
    if fallback is None and verify:
        fallback = optimistix_lm()
    if verify and _takes_manifold_spec(fallback):
        raise TypeError(
            "linear_solver(): fallback is a RiemannianOptimizer (its __call__ "
            "takes manifold_spec), but the fallback is called with the v1 "
            "protocol (residual_fn, theta_init). Use optimistix_lm(), "
            "scipy_lm() or another linear_solver(). For non-Euclidean "
            "parameters, pass the Riemannian optimizer to estimate() directly: "
            "the one-step linear solve is Euclidean-only."
        )
    return _LinearSolver(fallback=fallback, tol=tol, verify=verify)


__all__ = ["optimistix_lm", "scipy_lm", "linear_solver", "_supports_args"]
