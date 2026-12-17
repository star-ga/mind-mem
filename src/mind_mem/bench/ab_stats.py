"""The delta, with its uncertainty attached.

The design is paired: both arms attempt the same task, so the right test
is McNemar's, computed **exactly** (an exact binomial on the discordant
pairs) rather than through the chi-square approximation, which is not
trustworthy at the counts this benchmark produces.

Only the pairs where the arms disagreed carry information.  Ten tasks where
both arms failed say nothing; two tasks where they differed say a little.
That is why every summary reports ``n_discordant`` next to the headline,
and why :func:`smallest_significant_discordant` is reported too: below that
many discordant pairs **no** split can reach the significance level, so a
one-task difference is arithmetically incapable of being evidence and the
report says so instead of headlining it.

All arithmetic is exact integer / rational (``math.comb`` and
``fractions.Fraction``); the reported p-value is rounded once, at the end,
for display.  Nothing here reads a clock.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from math import comb
from typing import Any, Iterable, Sequence

#: Conventional threshold. Stated, not hidden, and reported with the result.
DEFAULT_ALPHA = Fraction(1, 20)

#: Guard against a pathological input dominating a run.
MAX_PAIRS = 100_000


@dataclass(frozen=True)
class PairedSummary:
    """Successes per arm and the exact paired test over their disagreements."""

    n_tasks: int
    memory_successes: int
    control_successes: int
    both: int
    memory_only: int
    control_only: int
    neither: int
    p_value: Fraction
    alpha: Fraction
    min_discordant_for_significance: int
    verdict: str
    note: str

    @property
    def n_discordant(self) -> int:
        return self.memory_only + self.control_only

    @property
    def delta(self) -> int:
        return self.memory_successes - self.control_successes

    def as_dict(self) -> dict[str, Any]:
        return {
            "n_tasks": self.n_tasks,
            "memory_successes": self.memory_successes,
            "control_successes": self.control_successes,
            "delta_successes": self.delta,
            "both_passed": self.both,
            "memory_only": self.memory_only,
            "control_only": self.control_only,
            "neither_passed": self.neither,
            "n_discordant": self.n_discordant,
            "test": "mcnemar_exact_two_sided",
            "p_value": round(float(self.p_value), 6),
            "alpha": round(float(self.alpha), 6),
            "min_discordant_for_significance": self.min_discordant_for_significance,
            "verdict": self.verdict,
            "note": self.note,
        }


def _discordant_total(memory_only: int, control_only: int) -> int:
    """The discordant pair count of both exact tests; refuses a negative count or more than ``MAX_PAIRS``."""
    if min(memory_only, control_only) < 0:
        raise ValueError("discordant counts cannot be negative")
    total = memory_only + control_only
    if total > MAX_PAIRS:
        raise ValueError(f"{total} discordant pairs exceeds the {MAX_PAIRS} guard")
    return total


def mcnemar_exact(memory_only: int, control_only: int) -> Fraction:
    """Two-sided exact McNemar p-value over the discordant pairs."""
    total = _discordant_total(memory_only, control_only)
    if total == 0 or memory_only == control_only:
        return Fraction(1)
    smaller = min(memory_only, control_only)
    tail = sum(comb(total, i) for i in range(smaller + 1))
    return min(Fraction(1), Fraction(2 * tail, 2**total))


def smallest_significant_discordant(alpha: Fraction = DEFAULT_ALPHA, limit: int = 200) -> int:
    """Fewest discordant pairs that could ever reach ``alpha``.

    A perfect split (every disagreement favouring one arm) is the most
    extreme outcome available at a given number of discordant pairs; if
    even that cannot clear ``alpha``, the sample is arithmetically
    incapable of significance and no result at that size is evidence.
    """
    for total in range(1, limit + 1):
        if mcnemar_exact(total, 0) <= alpha:
            return total
    return limit + 1  # pragma: no cover - unreachable for any sane alpha


def _verdict(summary: tuple[int, int], p_value: Fraction, alpha: Fraction, floor: int) -> tuple[str, str]:
    """Name the outcome honestly, including when there is nothing to name."""
    memory_only, control_only = summary
    total = memory_only + control_only
    if total == 0:
        return "no_evidence", "The arms agreed on every task; a paired test has nothing to work with."
    if total < floor:
        return (
            "underpowered",
            f"{total} discordant pair(s): below {floor}, no split can reach p<={float(alpha):g}, "
            "so this difference cannot be evidence at any effect size. Report it as noise.",
        )
    if p_value > alpha:
        return (
            "not_significant",
            f"{total} discordant pair(s) split {memory_only}/{control_only}; p={float(p_value):.4f} does not clear {float(alpha):g}.",
        )
    direction = "memory_better" if memory_only > control_only else "control_better"
    return direction, f"{total} discordant pair(s) split {memory_only}/{control_only}; p={float(p_value):.4f}."


def summarise(pairs: Sequence[tuple[bool, bool]] | Iterable[tuple[bool, bool]], alpha: Fraction = DEFAULT_ALPHA) -> PairedSummary:
    """Summarise ``(memory_success, control_success)`` pairs, one per task."""
    rows = list(pairs)
    both = sum(1 for m, c in rows if m and c)
    memory_only = sum(1 for m, c in rows if m and not c)
    control_only = sum(1 for m, c in rows if c and not m)
    neither = sum(1 for m, c in rows if not m and not c)
    p_value = mcnemar_exact(memory_only, control_only)
    floor = smallest_significant_discordant(alpha)
    verdict, note = _verdict((memory_only, control_only), p_value, alpha, floor)
    return PairedSummary(
        n_tasks=len(rows),
        memory_successes=both + memory_only,
        control_successes=both + control_only,
        both=both,
        memory_only=memory_only,
        control_only=control_only,
        neither=neither,
        p_value=p_value,
        alpha=alpha,
        min_discordant_for_significance=floor,
        verdict=verdict,
        note=note,
    )


@dataclass(frozen=True)
class NonInferioritySummary:
    """One-sided paired "not worse than the control by ``delta``" result."""

    n_tasks: int
    memory_only: int
    control_only: int
    delta: Fraction
    alpha: Fraction
    p_value: Fraction
    min_discordant_for_noninferiority: int
    verdict: str
    note: str

    @property
    def n_discordant(self) -> int:
        return self.memory_only + self.control_only

    def as_dict(self) -> dict[str, Any]:
        return {
            "test": "paired_noninferiority_exact_one_sided",
            "n_tasks": self.n_tasks,
            "memory_only": self.memory_only,
            "control_only": self.control_only,
            "n_discordant": self.n_discordant,
            "delta": f"{self.delta.numerator}/{self.delta.denominator}",
            "alpha": round(float(self.alpha), 6),
            "p_value": round(float(self.p_value), 6),
            "min_discordant_for_noninferiority": self.min_discordant_for_noninferiority,
            "verdict": self.verdict,
            "note": self.note,
        }


def _check_margin(delta: Fraction) -> None:
    if not 0 < delta < 1:
        raise ValueError(f"margin delta must lie strictly between 0 and 1, got {delta}")


def noninferiority_p_value(memory_only: int, control_only: int, delta: Fraction) -> Fraction:
    """One-sided exact p-value against H0: the new arm loses at least ``delta`` of all tasks.

    Conditional on the discordant pairs, a loss has probability
    ``(s + delta) / (2 s)`` where ``s`` is the discordant share of all tasks;
    that is smallest at ``s = 1``, giving ``(1 + delta) / 2``.  Testing at that
    boundary is conservative for every ``s``, so a pass is a valid
    "not worse" claim (it may need more pairs than an unconditional test).
    """
    _check_margin(delta)
    total = _discordant_total(memory_only, control_only)
    if total == 0:
        return Fraction(1)
    loss = (1 + delta) / 2
    num, den = loss.numerator, loss.denominator
    tail = sum(comb(total, i) * num**i * (den - num) ** (total - i) for i in range(control_only + 1))
    return Fraction(tail, den**total)


def smallest_noninferior_discordant(delta: Fraction, alpha: Fraction = DEFAULT_ALPHA, limit: int = 2000) -> int:
    """Fewest discordant pairs at which ``non_inferior`` is reachable (zero losses)."""
    for total in range(1, limit + 1):
        if noninferiority_p_value(total, 0, delta) <= alpha:
            return total
    return limit + 1


def summarise_noninferiority(
    pairs: Sequence[tuple[bool, bool]] | Iterable[tuple[bool, bool]],
    delta: Fraction,
    alpha: Fraction = DEFAULT_ALPHA,
) -> NonInferioritySummary:
    """Summarise ``(memory_success, control_success)`` pairs against a frozen margin."""
    rows = list(pairs)
    memory_only = sum(1 for m, c in rows if m and not c)
    control_only = sum(1 for m, c in rows if c and not m)
    p_value = noninferiority_p_value(memory_only, control_only, delta)
    floor = smallest_noninferior_discordant(delta, alpha)
    total = memory_only + control_only
    margin = f"{float(delta):g}"
    if total < floor:
        verdict = "underpowered"
        note = (
            f"{total} discordant pair(s): below {floor}, non_inferior is unreachable at margin {margin} "
            f"and alpha {float(alpha):g}, whatever the split."
        )
    elif p_value <= alpha:
        verdict = "non_inferior"
        note = f"{total} discordant pair(s) split {memory_only}/{control_only}; p={float(p_value):.4f} excludes a loss of {margin} or more."
    else:
        verdict = "inferiority_not_excluded"
        note = f"{total} discordant pair(s) split {memory_only}/{control_only}; p={float(p_value):.4f} does not exclude a loss of {margin}."
    return NonInferioritySummary(len(rows), memory_only, control_only, delta, alpha, p_value, floor, verdict, note)
