"""The fix table: each failed check maps to one fix.

AlphaForge does not let the model decide freely how to repair a failing alpha: each kind
of failure has one prescribed change (high turnover -> decay, weight concentration ->
spread the weight, crowding -> combine independent data, ...). The program reads the
failure from the numbers and the table gives the change; the LLM only writes it.

A fix whose change is a setting is applied by the program itself, without an LLM call.
"""

from dataclasses import dataclass

from alpha_orchestrator.factory.config import Gates
from alpha_orchestrator.factory.models import SimulationORM

DECAYS = (0, 2, 5, 10, 21, 42)  # each step roughly halves turnover
FITNESS_TURNOVER_FLOOR = 0.125  # fitness divides returns by max(turnover, 0.125)


@dataclass(frozen=True)
class Fix:
    failure: str  # what failed, in words
    change: str  # one of the mutation change types: setting/window/operator/field/rewrite
    instruction: str  # what the change must do
    decay: int | None = None  # set for a program-applied decay change


def next_decay(current: int) -> int | None:
    return next((d for d in DECAYS if d > current), None)


def for_train(
    sim: SimulationORM,
    region: str,
    gates: Gates,
    tried: set[str],
    band: tuple[float, float] = (0.0, 1.0),
    has_window: bool = True,
    has_family: bool = True,
) -> Fix | None:
    """The fix for the best expression of a round, from its training numbers.
    `tried` holds the change types already used on this hypothesis, so a failure that
    persists moves down its list instead of repeating the same fix. An item the expression
    cannot take is skipped: no window to move (`has_window`), no other field of the same
    family to swap in (`has_family`). None when the list is used up."""
    sharpe = sim.train_sharpe or 0.0
    fitness = sim.train_fitness or 0.0
    turnover = sim.train_turnover or 0.0
    decay = int((sim.settings or {}).get("decay") or 0)
    nxt = next_decay(decay)
    line = gates.sharpe_line(region)

    too_fast = turnover > min(gates.turnover_max, band[1])  # above what the claim predicts
    if too_fast or (
        sharpe >= line and fitness < gates.fitness_min and turnover >= FITNESS_TURNOVER_FLOOR
    ):
        if nxt is not None:
            what = "turnover too high" if too_fast else "fitness too low"
            return Fix(what, "setting", f"raise decay from {decay} to {nxt}", decay=nxt)
        return Fix(
            "turnover too high at the largest decay",
            "window" if has_window else "operator",
            (
                "use longer windows so the signal changes more slowly"
                if has_window
                else "wrap the expression in one operator that averages it over time"
            ),
        )
    if turnover < gates.turnover_min:
        return Fix(
            "turnover too low",
            "window" if has_window else "operator",
            (
                "use shorter windows so the signal reacts within the holding period"
                if has_window
                else "wrap the expression in one operator that measures its recent change"
            ),
        )
    if sharpe >= line and fitness < gates.fitness_min:
        return Fix(
            "fitness too low at low turnover",
            "operator",
            "make the signal more decisive: a nonlinear or group-relative transform of the "
            "same input, so each position earns more",
        )
    # Sharpe below the line: windows first (cheapest), then operator form, then the field.
    for change, possible, instruction in (
        ("window", has_window, "move the windows toward the holding period of the claim"),
        (
            "operator",
            True,
            "change the operator form that turns the field into a signal, or wrap the whole "
            "expression in one more operator, such as a comparison within the industry",
        ),
        ("field", has_family, "swap the field for another field of the same family"),
    ):
        if possible and change not in tried:
            return Fix("Sharpe below the line", change, instruction)
    return None


# Platform check name fragments -> the fix. Matched on the check's name, in order.
PLATFORM_FIXES: tuple[tuple[str, str, str], ...] = (
    (
        "PROD_CORRELATION",
        "rewrite",
        "the signal is crowded: keep the claim and the dataset but measure it differently (a "
        "change instead of a level, or relative to the stock's own history or its group), and "
        "do not re-use any helper field listed as crowded",
    ),
    (
        "SELF_CORRELATION",
        "rewrite",
        "too close to an alpha already submitted: keep the claim but change the structure "
        "(a different operator form or a group-relative version)",
    ),
    (
        "POOL_CORRELATION",
        "rewrite",
        "too close to another pool alpha: keep the claim but change the structure (a "
        "different operator form or a group-relative version)",
    ),
    (
        "WEIGHT",
        "operator",
        "weight is concentrated in few stocks: rank or group-normalize the signal and fill "
        "missing values so that every covered stock gets a position",
    ),
    (
        "SUB_UNIVERSE",
        "operator",
        "the signal fails in the largest stocks: compare within the groups in "
        "'grouping_identifiers' or use a slower version that large, liquid stocks can follow",
    ),
    (
        "ROBUST_UNIVERSE",
        "operator",
        "the signal weakens in the platform's robust universe of liquid stocks: rank it "
        "or compare it within the groups in 'grouping_identifiers', and use a slower version, "
        "so liquid stocks carry it too",
    ),
    (
        "ASI_JPN",
        "operator",
        "the signal fails in Japan: make it relative within each country (rank or "
        "neutralize it by country) so Japan is not ranked against the rest of Asia",
    ),
    (
        "COVERAGE",
        "operator",
        "too few stocks get a value: backfill missing values or use a field " "with wider coverage",
    ),
    (
        "LADDER",
        "rewrite",
        "recent years are weak: keep the claim and the dataset but use a form that depends "
        "less on one period, such as a rank against the stock's own history",
    ),
    (
        "2Y",
        "rewrite",
        "recent years are weak: keep the claim and the dataset but use a form that depends "
        "less on one period, such as a rank against the stock's own history",
    ),
)


def for_platform(failed_checks: list[str]) -> Fix:
    """The fix for an alpha that passed the train and test gates but failed a platform
    check."""
    for name in failed_checks:
        for fragment, change, instruction in PLATFORM_FIXES:
            if fragment in name.upper():
                return Fix(f"platform check {name}", change, instruction)
    names = ", ".join(failed_checks) or "unknown"
    return Fix(
        f"platform check {names}",
        "rewrite",
        "keep the claim and change the implementation so the failed check passes",
    )


def is_correlation(failed_checks: list[str]) -> bool:
    return any("CORRELATION" in n.upper() for n in failed_checks)
