"""Many starts find the right fringe order, and the layer count by BIC picks the structure the
synthetic data came from."""

import math

import numpy as np
from reflectosim import Instrument, Layer, Stack, tth_to_q

from reflectofit.data import Curve
from reflectofit.model import Model
from reflectofit.search import GRID, best_of, criterion, layer_count, thickness_starts

S = 1e8
Q = tth_to_q(np.linspace(0.1, 6.0, 300))
SUB = Layer(20.07 + 0.46j, roughness=3, name="substrate")
INST = Instrument(i0=1.0, background=1e-7, sigma_q=5e-4)
COMMON = {"i0": (0.5, 2.0), "log10_background": (-10.0, -6.0)}


def one_layer(d: float, sld: float = 45.0) -> Model:
    free = {
        "film.thickness": (0.4 * d, 1.8 * d),
        "film.roughness": (1, 15),
        "film.sld": (20, 80),
    } | COMMON
    return Model(Stack([Layer(sld + 1.5j, d, 5, "film")], SUB), INST, free)


def two_layers(d: float, sld: float = 45.0, cap: float = 30.0) -> Model:
    free = {
        "film.thickness": (0.4 * d, 1.8 * d),
        "film.roughness": (1, 15),
        "film.sld": (20, 80),
        "cap.thickness": (5, 80),
        "cap.roughness": (1, 10),
        "cap.sld": (5, 40),
    } | COMMON
    return Model(
        Stack([Layer(15 + 0.3j, cap, 3, "cap"), Layer(sld + 1.5j, d, 5, "film")], SUB), INST, free
    )


def poisson(model: Model, seed: int = 3, q=Q) -> Curve:
    r = model.curves(q, model.start())[0]
    return Curve(q, np.random.default_rng(seed).poisson(S * r).astype(float))


def test_thickness_starts_halve_and_double_each_guess_add_the_grid_and_close_in_on_thick_films():
    ds = thickness_starts([120.0, None, float("nan"), 0.0, 700.0])
    assert {60.0, 120.0, 240.0, 350.0, 700.0, 1400.0} <= set(ds) and set(GRID) <= set(ds)
    assert {630.0, 686.0, 714.0, 770.0} <= set(ds)  # every 2 % within 10 % of 700
    assert 117.6 not in ds  # not for a thin film
    assert ds == sorted(ds) and all(10 <= d <= 1500 for d in ds)
    assert thickness_starts([], grid=()) == []
    # with q_span the step is pi / (guess q_span) when below 2 %: 700 Å over 0.55 1/Å, 0.82 %
    fine = thickness_starts([700.0], grid=(), q_span=0.55)
    dense = [d for d in fine if 630 <= d <= 770]
    assert len(dense) == 2 * int(0.10 / (math.pi / (700 * 0.55))) + 1
    assert thickness_starts([700.0], grid=(), q_span=0.05) == thickness_starts([700.0], grid=())


def test_the_lowest_objective_wins_over_a_start_a_fringe_order_away():
    truth = one_layer(600.0)
    data = poisson(truth)
    found = best_of(
        [one_layer(d) for d in (430.0, 600.0 * 1.04)], data, loss="poisson", counts_scale=S
    )
    assert found.best is not None and abs(found.best.values["film.thickness"] - 600.0) < 2.0
    assert len(found.tries) == 2 and all("objective" in t for t in found.tries)
    far, near = found.tries
    assert (
        abs(far["values"]["film.thickness"] - 600.0) > 5.0 and far["objective"] > near["objective"]
    )


def test_a_start_that_cannot_be_fitted_is_recorded_and_skipped():
    data = poisson(one_layer(240.0))
    broken = Model(Stack([Layer(45 + 1.5j, 240, 5, "film")], SUB), INST, {"film.sld": (20, 80)})
    # the poisson loss without counts_scale raises
    found = best_of([broken], Curve(data.q, data.y), loss="poisson")
    assert found.best is None and "error" in found.tries[0]


def test_one_layer_data_choose_one_layer_and_two_layer_data_choose_two():
    for truth, want in ((one_layer(240.0), "1"), (two_layers(240.0), "2")):
        data = poisson(truth)
        d0 = truth.value("film.thickness") * 1.03
        got = layer_count(
            {"1": [one_layer(d0)], "2": [two_layers(d0)]}, data, loss="poisson", counts_scale=S
        )
        assert got.best == want, (want, got.bic)
        assert got.margin() > 10 and got.result is got.fits[want].best


def test_with_the_log_loss_the_gaussian_bic_compares_the_candidates():
    data = poisson(two_layers(240.0))
    curve = Curve(data.q, np.maximum(data.y, 1) / S)
    got = layer_count({"1": [one_layer(247.0)], "2": [two_layers(247.0)]}, curve, loss="log")
    res = got.result
    assert got.best == "2" and math.isnan(res.bic)
    n, k = res.n_points, len(res.values)
    assert criterion(res) == n * math.log(res.objective / n) + k * math.log(n)


def test_nothing_fitted_chooses_nothing():
    got = layer_count({"1": []}, poisson(one_layer(240.0)), loss="poisson", counts_scale=S)
    assert got.best is None and got.result is None and got.bic == {}


def test_a_thick_film_needs_starts_closer_than_two_percent_and_q_span_gives_them():
    # 1400 Å over q 0.007-0.557: one fringe order is 2 pi / (1400 x 0.55) = 0.8 %. With the log
    # loss a start 1 % off ends an order away; the poisson loss has a wider basin.
    q = tth_to_q(np.linspace(0.1, 7.83, 500))
    span = float(q.max() - q.min())
    data = poisson(one_layer(1400.0), q=q)
    curve = Curve(data.q, np.maximum(data.y, 1) / S)
    guess = 1414.0  # 1 % off: the nearest 2 % start is the guess itself
    coarse = thickness_starts([guess], grid=())
    fine = thickness_starts([guess], grid=(), q_span=span)
    assert len(fine) > len(coarse) and min(abs(d - 1400.0) for d in fine) < 3.0
    got = {}
    for name, ds in (("coarse", coarse), ("fine", fine)):
        near = [d for d in ds if abs(d / guess - 1) <= 0.025]  # starts further off end further off
        best = best_of([one_layer(d) for d in near], curve, loss="log").best
        got[name] = best.values["film.thickness"]
    assert abs(got["fine"] - 1400.0) < 1.0, got
    assert abs(got["coarse"] - 1400.0) > 5.0, got
