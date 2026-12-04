"""Fits recover a known structure from synthetic Poisson data; models round-trip through TOML."""

import numpy as np
import pytest
from reflectosim import Instrument, Layer, Stack, tth_to_q

from reflectofit.data import Curve
from reflectofit.fit import _covariance, _jacobian, _setup, de, lsq, score, trust_bounds
from reflectofit.model import Model, dumps, load

S = 1e8
TRUTH = Model(
    Stack([Layer(45 + 1.5j, 240, 6, "film")], Layer(20.07 + 0.46j, roughness=3, name="substrate")),
    Instrument(i0=1.0, background=1e-7, sigma_q=5e-4),
    {
        "film.thickness": (150, 350),
        "film.roughness": (1, 15),
        "film.sld": (20, 80),
        "i0": (0.5, 2.0),
        "log10_background": (-10, -6),
    },
)
Q = tth_to_q(np.linspace(0.1, 9.0, 400))


def _data(seed=3) -> Curve:
    r = TRUTH.curves(Q, TRUTH.start())[0]
    counts = np.random.default_rng(seed).poisson(S * r).astype(float)
    return Curve(Q, counts)


def _start(**changes) -> Model:
    values = dict(zip(TRUTH.names, TRUTH.start(), strict=True)) | changes
    return TRUTH.with_values(np.array([values[k] for k in TRUTH.names]))


def test_lsq_poisson_recovers_the_truth_within_its_errors():
    res = lsq(
        _start(**{"film.thickness": 252, "film.sld": 42, "film.roughness": 4}),
        _data(),
        loss="poisson",
        counts_scale=S,
    )
    assert res.success
    truth = dict(zip(TRUTH.names, TRUTH.start(), strict=True))
    for k, v in res.values.items():
        assert abs(v - truth[k]) < 4 * res.errors[k], k
    assert res.at_bound == []
    assert res.objective < 1.3 * Q.size
    assert np.isfinite(res.bic)


def test_lsq_log_loss_on_reflectivity_data():
    data = _data()
    curve = Curve(data.q, data.y / S)
    res = lsq(_start(**{"film.thickness": 246}), curve, loss="log")
    assert res.values["film.thickness"] == pytest.approx(240, abs=0.5)
    assert np.isnan(res.bic)


def test_de_finds_the_basin_from_the_bounds_alone():
    res = de(TRUTH, _data(), loss="poisson", counts_scale=S, popsize=15, maxiter=60, seed=1)
    assert res.values["film.thickness"] == pytest.approx(240, abs=1.0)
    assert res.method == "de+lsq"


def test_trust_window_narrows_the_bounds():
    lo, hi = trust_bounds(_start(**{"film.thickness": 200}), 0.1)
    i = TRUTH.names.index("film.thickness")
    assert (lo[i], hi[i]) == pytest.approx((180, 220))


def test_poisson_needs_counts():
    with pytest.raises(ValueError, match="counts_scale"):
        lsq(TRUTH, _data(), loss="poisson")


def test_score_reports_every_available_kind():
    s = score(TRUTH, _data(), counts_scale=S)
    assert set(s) >= {"log", "raw", "poisson", "poisson_aic", "poisson_bic"}
    assert s["poisson"] < 1.3 * Q.size


def test_model_toml_round_trip(tmp_path):
    f = tmp_path / "m.toml"
    f.write_text(dumps(TRUTH), encoding="utf-8")
    back = load(f)
    assert back.names == TRUTH.names
    np.testing.assert_allclose(back.start(), TRUTH.start())
    np.testing.assert_allclose(
        back.curves(Q, back.start()), TRUTH.curves(Q, TRUTH.start()), rtol=1e-12
    )


def test_material_layers_in_toml(tmp_path):
    f = tmp_path / "m.toml"
    f.write_text(
        '[[layer]]\nname = "oxide"\nmaterial = "SiO2"\ndensity = 2.2\nthickness = 10\nroughness = 3\n'
        '[substrate]\nmaterial = "Si"\ndensity = 2.33\nroughness = 2\n',
        encoding="utf-8",
    )
    m = load(f)
    assert m.stack.substrate.sld == pytest.approx(20.071 + 0.457j, abs=1e-3)
    assert m.stack.names == ["oxide", "substrate"]


def test_unknown_parameter_is_rejected():
    with pytest.raises(ValueError, match="unknown parameter"):
        Model(TRUTH.stack, free={"flim.thickness": (1, 2)})


def test_a_parameter_pinned_on_its_bound_is_reported():
    pinned = Model(TRUTH.stack, TRUTH.instrument, TRUTH.free | {"film.thickness": (150, 230)})
    res = lsq(pinned, _data(), loss="poisson", counts_scale=S)
    assert res.at_bound == ["film.thickness"]


def test_lsq_jacobian_stays_inside_the_bounds():
    # A zero absorption bound: a derivative probe below it is a gain medium, which the forward model rejects.
    stack = Stack([Layer(40 + 0j, 100, 3, "film")], Layer(20 + 0j, roughness=3, name="substrate"))
    q = np.linspace(0.02, 0.2, 64)
    model = Model(stack, Instrument(), {"film.isld": (0, 1), "film.thickness": (80, 120)})
    res = lsq(model, Curve(q, Model(stack).curves(q, np.empty((1, 0)))[0]), loss="log")
    assert res.success
    assert res.values["film.isld"] == pytest.approx(0, abs=1e-3)
    assert res.values["film.thickness"] == pytest.approx(100, abs=0.1)


def _jacobian_case(**theta_at):
    model = _start(**{"film.thickness": 252})
    _, resid = _setup(model, Curve(Q, TRUTH.curves(Q, TRUTH.start())[0]), "log", None, None)
    lo, hi = model.bounds
    theta = model.start()
    for k, v in theta_at.items():
        theta[model.names.index(k)] = v(lo[model.names.index(k)])
    return resid, theta, lo, hi, 1e-6 * (hi - lo)


def test_jacobian_with_room_on_both_sides_is_the_central_difference_of_before():
    # The scheme before #18 for every parameter with room on both sides, including one closer to
    # its bound than the step (a shrunk central step): the result must be identical.
    resid, theta, lo, hi, step = _jacobian_case(**{"film.roughness": lambda lo: lo + 0.5e-6})
    p = theta.size
    h = np.minimum(step, np.minimum(theta - lo, hi - theta).clip(step * 1e-3))
    rows = np.repeat(theta[None], 2 * p, axis=0)
    rows[np.arange(p), np.arange(p)] += h
    rows[p + np.arange(p), np.arange(p)] -= h
    r = resid(rows)
    expected = ((r[:p] - r[p:]) / (2 * h[:, None])).T
    np.testing.assert_array_equal(_jacobian(resid, theta, lo, hi, step), expected)


def test_jacobian_on_a_bound_is_one_sided_into_the_interior():
    resid, theta, lo, hi, step = _jacobian_case(**{"film.roughness": lambda lo: lo})
    seen = []

    def spy(rows):
        seen.append(rows.copy())
        return resid(rows)

    jac = _jacobian(spy, theta, lo, hi, step)
    assert (seen[0] >= lo).all() and (seen[0] <= hi).all()
    k = 1
    up = theta.copy()
    up[k] += step[k]
    expected = (resid(up[None])[0] - resid(theta[None])[0]) / step[k]
    np.testing.assert_allclose(jac[:, k], expected, rtol=1e-9)


def test_a_parameter_left_on_its_bound_is_held_there_for_the_errors_of_the_others():
    # No footprint in the data: a free beam goes to its smallest width, which still clips the lowest
    # angles a little, so it ends on that bound. The other errors are then those of a fit with the beam
    # fixed there.
    inst = Instrument(i0=1.0, background=1e-7, sigma_q=5e-4, sample_length=20.0, beam_sigma=0.05)
    with_beam = Model(TRUTH.stack, inst, TRUTH.free | {"beam_sigma": (4e-3, 0.5)})
    res = lsq(with_beam, _data(), loss="poisson", counts_scale=S)
    assert res.at_bound == ["beam_sigma"] and res.degenerate == []
    assert np.isnan(res.errors["beam_sigma"])
    fixed = Model(res.model.stack, res.model.instrument, TRUTH.free)
    ref = lsq(fixed, _data(), loss="poisson", counts_scale=S)
    for k in TRUTH.free:
        assert res.errors[k] == pytest.approx(ref.errors[k], rel=1e-2), k


def test_parameters_the_data_cannot_separate_are_named_and_get_no_error():
    # Two layers of one material: only their total thickness is seen.
    film = 45 + 1.5j
    stack = Stack(
        [Layer(film, 120, 6, "a"), Layer(film, 120, 3, "b")],
        Layer(20.07 + 0.46j, roughness=3, name="substrate"),
    )
    free = {
        "a.thickness": (60, 180),
        "b.thickness": (60, 180),
        "a.roughness": (1, 15),
        "i0": (0.5, 2.0),
        "log10_background": (-10, -6),
    }
    model = Model(stack, TRUTH.instrument, free)
    counts = np.random.default_rng(3).poisson(S * model.curves(Q, model.start())[0]).astype(float)
    res = lsq(model, Curve(Q, counts), loss="poisson", counts_scale=S)
    assert res.degenerate == ["a.thickness", "b.thickness"] and res.at_bound == [], res.errors
    assert np.isnan(res.errors["a.thickness"]) and np.isnan(res.errors["b.thickness"])
    for k in ("a.roughness", "i0", "log10_background"):
        assert 0 < res.errors[k] < np.inf, k


def test_a_small_loading_on_an_exact_null_direction_still_makes_a_parameter_degenerate():
    # Columns e1, (e1 + 1e-4 e2) / |.|, e2: one exact null direction, with the third parameter at a
    # loading of about 7e-5 in it. It can move without changing the residuals, so it gets no error.
    e1, e2 = np.eye(5)[0], np.eye(5)[1]
    jac = np.column_stack([e1, (e1 + 1e-4 * e2) / np.hypot(1, 1e-4), e2])
    cov, degenerate = _covariance(jac, np.ones(3, bool))
    assert degenerate.tolist() == [True, True, True]
    assert np.isnan(np.diag(cov)).all()


def test_a_parameter_outside_the_null_direction_keeps_its_whole_variance():
    # The same pair, with the third column on an axis of its own: the pair is degenerate, the third
    # parameter has its variance (1 for a unit column).
    e1, e2, e3 = np.eye(5)[0], np.eye(5)[1], np.eye(5)[2]
    jac = np.column_stack([e1, e1 + 1e-12 * e2, e3])
    cov, degenerate = _covariance(jac, np.ones(3, bool))
    assert degenerate.tolist() == [True, True, False]
    assert cov[2, 2] == pytest.approx(1.0)
