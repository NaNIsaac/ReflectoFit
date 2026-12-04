"""Many starts and the number of layers: which minimum to keep, and how many layers the data carry.

Least squares on a reflectivity curve ends in the minimum nearest its start. One fringe order in
thickness is 2 pi / q_span (q_span the curve's q range), relative 2 pi / (d q_span), and a start
more than half of that off ends an order away: for 700 Å over 0.55 1/Å the order is 1.6 % and
the basin 0.8 %. So the thickness starts are a few guesses (a Kiessig estimate, a quick estimate
from elsewhere), each halved and doubled, a fixed grid no wrong guess can hide, and for thick films
starts within 10 % of each guess, spaced min(2 %, pi / (d q_span)) when q_span is given and 2 %
otherwise; the fit with the lowest objective is kept.

The number of layers is then the candidate with the lowest BIC. With a likelihood loss
(``poisson``, ``chi2``) that is the fit's own BIC; with ``log`` or ``raw`` it is the Gaussian BIC
of the residuals, n ln(RSS / n) + k ln n, which assumes independent errors of one unknown size.
On a measured curve the log residuals are mostly model error and correlated from point to point,
so BIC differences overstate the evidence for an added layer: there a ``margin()`` over 10 is
necessary, not sufficient.
"""

import math
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field

from reflectofit.data import Curve
from reflectofit.fit import FitResult, lsq
from reflectofit.model import Model

GRID = (50.0, 100.0, 200.0, 400.0, 800.0)
DENSE_FROM = 200.0
DENSE_STEP = 0.02
DENSE_WITHIN = 0.10


def thickness_starts(
    guesses: Iterable[float | None],
    grid: Iterable[float] = GRID,
    dense_from: float = DENSE_FROM,
    lo: float = 10.0,
    hi: float = 1500.0,
    q_span: float | None = None,
) -> list[float]:
    """Thickness starts in Å, sorted: each guess x0.5, x1 and x2, the grid, and for guesses of
    ``dense_from`` or more starts within 10 %, every min(2 %, pi / (guess q_span)) with the
    curve's q range ``q_span`` in 1/Å, every 2 % without; only those within [lo, hi]. A guess of
    None or not above zero is left out."""
    gs = [float(g) for g in guesses if g is not None and math.isfinite(g) and g > 0]
    ds = {round(f * g, 1) for g in gs for f in (0.5, 1.0, 2.0)} | {float(d) for d in grid}
    for g in (g for g in gs if g >= dense_from):
        step = min(DENSE_STEP, math.pi / (g * q_span)) if q_span else DENSE_STEP
        n = int(DENSE_WITHIN / step + 1e-9)
        ds |= {round(g * (1 + step * k), 1) for k in range(-n, n + 1)}
    return sorted(d for d in ds if lo <= d <= hi)


@dataclass
class Search:
    best: FitResult | None
    tries: list[dict] = field(default_factory=list)
    """Each start: its index, and the objective and values it ended at or the error it raised."""


def best_of(models: Iterable[Model], curve: Curve, **lsq_args) -> Search:
    """``lsq`` from every start model; the lowest objective is kept. A start the forward model
    cannot evaluate is recorded with its error and skipped."""
    out = Search(None)
    for i, model in enumerate(models):
        try:
            res = lsq(model, curve, **lsq_args)
        except (ValueError, FloatingPointError, ArithmeticError) as exc:
            out.tries.append({"start": i, "error": repr(exc)})
            continue
        out.tries.append({"start": i, "objective": res.objective, "values": res.values})
        if out.best is None or res.objective < out.best.objective:
            out.best = res
    return out


def criterion(res: FitResult) -> float:
    """The BIC to compare candidates by: the fit's own with a likelihood loss, else Gaussian.
    For ``log`` and ``raw`` the RSS is ``res.objective``, the plain sum of squared residuals;
    ``layer_count`` fits every candidate to the same points, so n is the same for all."""
    if math.isfinite(res.bic):
        return res.bic
    n, k = res.n_points, len(res.values)
    return n * math.log(max(res.objective, 1e-300) / n) + k * math.log(n)


@dataclass
class LayerCount:
    best: str | None
    """The candidate with the lowest BIC; None when no candidate could be fitted."""
    bic: dict[str, float]
    fits: dict[str, Search]

    @property
    def result(self) -> FitResult | None:
        return None if self.best is None else self.fits[self.best].best

    def margin(self) -> float:
        """How much lower the chosen BIC is than the next candidate's (inf with one candidate).
        Under 2 the data hardly prefer it; over 10 strongly."""
        rest = sorted(v for k, v in self.bic.items() if k != self.best)
        return rest[0] - self.bic[self.best] if rest and self.best is not None else math.inf


def layer_count(
    candidates: Mapping[str, Iterable[Model]],
    curve: Curve,
    search: Callable[..., Search] = best_of,
    **lsq_args,
) -> LayerCount:
    """Fit every candidate structure from its starts and choose the lowest BIC (``criterion``).
    ``candidates`` maps a name (``"1 layer"``, ``"film/oxide"``) to its start models; all are
    fitted to the same points with the same loss, so the BICs compare."""
    fits = {name: search(starts, curve, **lsq_args) for name, starts in candidates.items()}
    bic = {name: criterion(s.best) for name, s in fits.items() if s.best is not None}
    return LayerCount(min(bic, key=bic.__getitem__) if bic else None, bic, fits)
