"""Hedging policies for the Phase 3 cost-vs-risk study.

A policy answers one question, once per observation step: **should the book be
re-hedged now?** It does *not* decide the target — when a policy fires, the event
loop (`loop.py`) always hedges the book back to delta-neutral (hedge-to-zero,
`shares = -delta*M`). Keeping "when" (the policy) separate from "to what target"
(the loop) is deliberate:

  * all three Phase 3 policies share the same hedge-to-zero target, so putting it
    in each policy would just duplicate it; and
  * the band-edge target variant (hedge back to the band, not to zero) is a
    deferred *loop* option, not a different policy — see PHASE_3.md §4.

So every policy here is a pure timing rule: `should_hedge(ctx) -> bool`.

Day 0 is never gated by a policy. The loop always establishes the initial
delta-neutral hedge on day 0 (you have just bought the option); policies are
consulted only on steps 1..D-1. Expiry (step D) settles to intrinsic and does
not hedge. This matches the Phase 2 event ordering (`engine.py:140`) and is what
lets `FixedInterval(1)` reproduce the vectorized `run_paths` path-for-path — the
equivalence test / trust anchor.

The three policies (PHASE_3.md §4):
  * ``FixedInterval(n)`` — clock-based: hedge every ``n`` steps, ignore delta.
  * ``Threshold(band)``  — need-based: hedge when ``|net_delta| > band``.
  * ``Adaptive(c)``      — threshold with a gamma/cost-aware band that widens with
                           dollar-gamma and cost, ``band = c*(kappa*Gamma^2)^(1/3)``.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class StepContext:
    """Everything a policy may consult at one observation step.

    One context object is handed to the policy on each step so the three policies
    share a single call signature even though each reads a different field.

    Attributes
    ----------
    step : int
        Observation-step index (0 is day 0, D is expiry). Clock-based policies
        key off this.
    net_delta : float
        The book's residual directional exposure in **share-equivalents**:
        ``option_delta*M + shares`` (long option delta at market IV, plus the
        hedge shares held). ~0 right after a hedge; drifts between hedges as the
        option delta moves with S. Threshold/adaptive test this.
    position_gamma : float
        Position gamma at market IV: ``gamma_per_share * M``. This is exactly the
        rate at which ``net_delta`` drifts per unit move in S
        (``d(net_delta)/dS``), which is why the adaptive band keys off it. Blows
        up for an ATM option as expiry approaches — the "widen near expiry"
        behavior enters here, through dollar-gamma, not the clock.
    cost_per_share : float
        Per-share transaction cost in force (half-spread + fees). Constant within
        a run in Phase 3 (Version A), swept across runs. The adaptive band's
        ``kappa^(1/3)`` factor reads it so one scale ``c`` can span the cost sweep.
    """

    step: int
    net_delta: float
    position_gamma: float
    cost_per_share: float


@dataclass(frozen=True)
class FixedInterval:
    """Hedge every ``n`` observation steps; ignores delta entirely (clock-based).

    ``n = 1`` hedges every step (reproduces Phase 2's unconditional daily hedge on
    the daily grid — the equivalence anchor); large ``n`` approaches hedge-once.
    The sweep knob is ``n``: larger ``n`` = hedge less = move up-and-right on the
    frontier (less cost, more residual-delta variance).
    """

    n: int

    def __post_init__(self) -> None:
        if self.n < 1:
            raise ValueError(f"FixedInterval n must be >= 1, got {self.n}")

    def should_hedge(self, ctx: StepContext) -> bool:
        return ctx.step % self.n == 0

    @property
    def label(self) -> str:
        return f"fixed(N={self.n})"


@dataclass(frozen=True)
class Threshold:
    """Hedge when ``|net_delta| > band``; ignores the clock (need-based).

    ``band`` is a no-trade half-width in **share-equivalents** (same units as
    ``net_delta``): let the book's residual delta wander inside ``[-band, +band]``
    and only re-hedge when it leaves. The sweep knob is ``band``: wider band =
    hedge less = up-and-right on the frontier. ``band = 0`` hedges whenever delta
    is non-zero (≈ every step).
    """

    band: float

    def __post_init__(self) -> None:
        if self.band < 0:
            raise ValueError(f"Threshold band must be >= 0, got {self.band}")

    def should_hedge(self, ctx: StepContext) -> bool:
        return abs(ctx.net_delta) > self.band

    @property
    def label(self) -> str:
        return f"threshold(band={self.band:g})"


@dataclass(frozen=True)
class Adaptive:
    """Threshold whose band widens with dollar-gamma and cost.

        band = c * (cost_per_share * position_gamma**2) ** (1/3)

    The Whalley-Wilmott (1997) optimal no-trade-band *shape*, specialized to our
    per-share flat cost and variance objective (derivation in PHASE_3.md §6). It
    widens as gamma rises (⟹ automatically near expiry for this fixed-vol,
    fixed-strike setup) and as fees rise (``kappa^(1/3)``). Only the overall scale
    ``c`` is swept; the shape is held fixed, and it is the empirical frontier
    comparison against a constant ``Threshold`` that tests whether the shape earns
    its keep.

    Units note: ``c`` carries whatever units reconcile ``(kappa*Gamma^2)^(1/3)``
    to share-equivalents, and absorbs the λ / utility-vs-variance constant from
    the derivation. It is a swept scale, not a calibrated physical quantity. When
    ``cost_per_share`` or ``position_gamma`` is 0 the band is 0 (hedge whenever
    delta is non-zero) — the correct zero-cost / zero-gamma limit.
    """

    c: float

    def __post_init__(self) -> None:
        if self.c < 0:
            raise ValueError(f"Adaptive scale c must be >= 0, got {self.c}")

    def band(self, ctx: StepContext) -> float:
        """The current no-trade half-width at this step's gamma and cost."""
        return self.c * (ctx.cost_per_share * ctx.position_gamma ** 2) ** (1.0 / 3.0)

    def should_hedge(self, ctx: StepContext) -> bool:
        return abs(ctx.net_delta) > self.band(ctx)

    @property
    def label(self) -> str:
        return f"adaptive(c={self.c:g})"
