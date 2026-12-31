"""The time of minimum projected separation, T_T, and `fittt`.

T_T is the center of a transit; on an inclined eccentric orbit it is not
the conjunction T_C.  A transit pins T_T almost independently of e, omega
and i, while T_C has to move with them, so on a transit-timed orbit the
sampler moves T_T (`fittt`, on by default) and derives T_C.

Checked here: the offset against EXOFASTv2's own iteration (tc2tt.pro), the
cap that keeps the solve defined off the transit, the gradient, the
inverse pair, the default and its refusals, and that the derived T_C starts
on the user's seed.

See src/exozippy/components/orbit/orbit.md, "Sampling the transit time
(`fittt`)".
"""

from pathlib import Path

import numpy as np
import pytensor
import pytensor.tensor as pt
import pytest

from exozippy.components.orbit import physics
from exozippy.system import System
from exozippy.yamlio import load_system_config

HAT3 = Path(__file__).resolve().parent.parent / "examples" / "hat3"


def _exofast_tt_minus_tc(e, inc, w, period):
    """EXOFASTv2's tc2tt.pro (Csizmadia 2020 eq 14 by fixed point), then the
    phase difference exofast_getphase takes, transcribed."""
    theta = 0.0
    for _ in range(100):
        new = np.arctan(
            -e
            * np.cos(w)
            * np.cos(inc) ** 2
            / (np.cos(theta) * np.sin(inc) ** 2 + e * np.sin(w))
        )
        if abs(new - theta) < 1e-15:
            theta = new
            break
        theta = new

    def m_of(nu):
        return physics.mean_anomaly_at_true_anomaly(e, nu, xp=np)

    dm = m_of(np.pi / 2 - w + theta) - m_of(np.pi / 2 - w)
    dm = (dm + np.pi) % (2 * np.pi) - np.pi
    return period * dm / (2 * np.pi)


def _transiting_orbits(n, seed=1):
    """Random orbits that transit (b <= 1 + p) and do not collide
    (a (1 - e) >= R_* (1 + p))."""
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < n:
        e = rng.uniform(0.0, 0.99)
        w = rng.uniform(-np.pi, np.pi)
        p = rng.uniform(0.01, 1.0)
        ar = rng.uniform(1.5, 300.0)
        if ar * (1 - e) < 1 + p:
            continue
        kappa = ar * (1 - e * e) / (1 + e * np.sin(w))
        c = rng.uniform(0.0, 1.0) * (1 + p) / kappa
        if c < 1:
            out.append((e, w, c))
    return out


def test_offset_matches_exofastv2_where_it_transits():
    for e, w, c in _transiting_orbits(4000):
        ours = physics.tt_minus_tc(e, w, c, 10.0, xp=np)
        theirs = _exofast_tt_minus_tc(e, np.arccos(c), w, 10.0)
        assert abs(ours - theirs) < 1e-12, (e, w, c)


def test_hd80606_offset():
    """Pearson et al. (2022)'s HD 80606 b: T_T is 12.5 min before T_C."""
    dt = physics.tt_minus_tc(
        0.93183,
        np.radians(-58.887),
        np.cos(np.radians(89.24)),
        111.436765,
        xp=np,
    )
    assert dt * 1440 == pytest.approx(-12.503, abs=1e-3)


def test_edge_on_or_circular_is_conjunction():
    for e, w in ((0.0, 0.3), (0.5, -1.0), (0.9, 2.0)):
        assert physics.tt_minus_tc(e, w, 0.0, 3.0, xp=np) == pytest.approx(
            0.0, abs=1e-15
        )
    assert physics.tt_minus_tc(0.0, 0.3, 0.4, 3.0, xp=np) == pytest.approx(
        0.0, abs=1e-15
    )


def test_cap_keeps_the_root_everywhere():
    """At the cap C_SAFE = (1 + e sin w)/(1 + e) -- the cos i of an orbit
    that both grazes and touches, which every transiting non-colliding orbit
    lies under -- the Newton solve lands on a MINIMUM of the projected
    separation (F = 0, F' > 0), and anything past the cap is held at it."""
    e = np.repeat(
        np.concatenate(
            [np.geomspace(1e-4, 0.05, 10), np.linspace(0.05, 0.9999, 60)]
        ),
        360,
    )
    w = np.tile(np.radians(np.arange(-180.0, 180.0, 1.0)), 70)
    c_safe = np.minimum((1 + e * np.sin(w)) / (1 + e), 1.0)
    for c in (c_safe, np.ones_like(e)):
        theta = physics._tt_theta(e, w, c, xp=np)
        c2 = np.minimum(c * c, c_safe * c_safe)
        s2 = 1 - c2
        a = e * np.sin(w)
        b = e * c2 * np.cos(w)
        f = np.sin(theta) * (s2 * np.cos(theta) + a) + b * np.cos(theta)
        df = s2 * np.cos(2 * theta) + a * np.cos(theta) - b * np.sin(theta)
        assert np.all(np.isfinite(theta))
        assert np.max(np.abs(f)) < 1e-12
        assert np.all(df > 0)


def test_gradient_is_exact_and_finite_past_the_cap():
    e, w, c, per = pt.dscalars("e", "w", "c", "P")
    out = physics.tt_minus_tc(e, w, c, per)
    f = pytensor.function([e, w, c, per], out)
    g = pytensor.function([e, w, c, per], pt.grad(out, [e, w, c, per]))
    cases = [
        (0.93183, -1.0278, 0.01326, 111.4),  # HD 80606 b
        (0.5, -0.8, 0.3, 3.0),
        (0.9, -1.2, 0.9, 5.0),  # past the cap: held there, finite
        (0.3, 2.0, 0.95, 1.0),
        (0.0, 0.3, 0.5, 2.0),
        (0.99, -1.5, 1.0, 7.0),  # face on, near the fold
    ]
    h = 1e-6
    for args in cases:
        an = np.array(g(*args))
        assert np.all(np.isfinite(an)), args
        fd = []
        for j in range(4):
            up = list(args)
            dn = list(args)
            up[j] += h
            dn[j] -= h
            fd.append((f(*up) - f(*dn)) / (2 * h))
        np.testing.assert_allclose(an, fd, rtol=1e-5, atol=1e-9)


def test_tc_from_tt_inverts_tt():
    args = (0.6, -0.7, 0.05, 4.2)
    tc = 2455000.123
    tt = physics.calc_tt(pt.as_tensor(tc), *args).eval()
    back = physics.calc_tc_from_tt(pt.as_tensor(tt), *args).eval()
    assert back == pytest.approx(tc, abs=1e-12)


# ------------------------------------------------------------ the default


def _hat3(monkeypatch, tmp_path=None, edit=None, drop_transits=False):
    """examples/hat3, prepared.  `drop_transits` also writes a params file
    without the transit and band entries, which would otherwise name blocks
    the edited config no longer has."""
    import yaml

    monkeypatch.chdir(HAT3)
    config = load_system_config("hat3.yaml")
    if drop_transits:
        config.pop("transit", None)
        config.pop("band", None)
        params = yaml.safe_load((HAT3 / config["parameter_file"]).read_text())
        params = {
            k: v
            for k, v in params.items()
            if not k.startswith(("transit.", "band."))
        }
        path = tmp_path / "params.yaml"
        path.write_text(yaml.safe_dump(params))
        config["parameter_file"] = str(path)
    if edit is not None:
        edit(config)
    system = System(config)
    system.prepare()
    return system


def test_default_samples_tt_on_a_transit_timed_orbit(monkeypatch):
    system = _hat3(monkeypatch)
    orbit = system.active_components["orbit"]
    assert orbit.fittt == [True]
    assert orbit.epoch_modes[0].endswith("_tt")


def test_rv_only_orbit_has_no_tt(monkeypatch, tmp_path):
    system = _hat3(monkeypatch, tmp_path, drop_transits=True)
    orbit = system.active_components["orbit"]
    assert orbit.fittt == [False]
    assert orbit.epoch_modes[0] == "phase"
    assert "tt" not in orbit.manifest


def test_fittt_false_reports_tt(monkeypatch):
    def off(config):
        config["orbit"][0]["fittt"] = False

    system = _hat3(monkeypatch, edit=off)
    orbit = system.active_components["orbit"]
    assert orbit.epoch_modes[0].endswith("_tc")
    assert orbit.manifest["tt"]  # REPORTED, from tc


def test_explicit_fittt_without_a_transit_raises(monkeypatch, tmp_path):
    def on(config):
        config["orbit"][0]["fittt"] = True

    with pytest.raises(ValueError, match="no transit times this orbit"):
        _hat3(monkeypatch, tmp_path, edit=on, drop_transits=True)


def test_non_boolean_fittt_raises(monkeypatch):
    def bad(config):
        config["orbit"][0]["fittt"] = "yes"

    with pytest.raises(ValueError, match="must be true or false"):
        _hat3(monkeypatch, edit=bad)


def _pin_tc(tmp_path):
    """An edit that points hat3 at a copy of its params file with tc
    pinned."""
    import yaml

    def edit(config):
        params = yaml.safe_load((HAT3 / config["parameter_file"]).read_text())
        params["orbit.b.tc"] = dict(params["orbit.b.tc"], sigma=0.0)
        path = tmp_path / "pinned.params.yaml"
        path.write_text(yaml.safe_dump(params))
        config["parameter_file"] = str(path)

    return edit


def test_pinned_tc_samples_tc_directly(monkeypatch, tmp_path):
    system = _hat3(monkeypatch, edit=_pin_tc(tmp_path))
    orbit = system.active_components["orbit"]
    assert orbit.fittt == [False]
    assert orbit.epoch_modes == ["user_tc"]
    assert "phase" not in orbit.manifest


def test_a_bounded_tt_samples_tt_directly(monkeypatch, tmp_path):
    """A bound on `tt` is a statement about a SAMPLED coordinate, so a
    `fittt` orbit whose user bounded `tt` samples it, at their epoch, with
    their box, and derives `tc` from it."""
    import yaml

    def edit(config):
        params = yaml.safe_load((HAT3 / config["parameter_file"]).read_text())
        tc = float(params["orbit.b.tc"]["initval"])
        params["orbit.b.tt"] = {"lower": tc - 0.1, "upper": tc + 0.1}
        path = tmp_path / "bounded_tt.params.yaml"
        path.write_text(yaml.safe_dump(params))
        config["parameter_file"] = str(path)

    system = _hat3(monkeypatch, edit=edit)
    orbit = system.active_components["orbit"]
    assert orbit.fittt == [True]
    assert orbit.epoch_modes == ["user_tt"]
    assert orbit.tc_epoch.tolist() == [0]
    assert "phase" not in orbit.manifest


def test_pinned_tc_with_explicit_fittt_raises(monkeypatch, tmp_path):
    pin = _pin_tc(tmp_path)

    def on(config):
        pin(config)
        config["orbit"][0]["fittt"] = True

    with pytest.raises(ValueError, match="pinned, bounded or linked"):
        _hat3(monkeypatch, edit=on)


def _start(system, names):
    model = system.build_model()
    start = system.get_raw_start(model)
    # replace_rvs_by_values: compiled straight from the model's nodes, a
    # derived value would be a DRAW from the prior, fresh on every call.
    fn = model.compile_fn(
        model.replace_rvs_by_values([model[n] for n in names]),
        inputs=model.value_vars,
        on_unused_input="ignore",
    )
    return [np.ravel(x)[0] for x in fn(start)]


def test_tt_sits_the_offset_from_the_derived_tc(monkeypatch):
    """At the start, and at any point, the derived conjunction sits exactly
    T_T - T_C before the transit time the phase places.  (hat3's seed is
    ~1760 periods from its TESS data, so the phase is measured from a
    reference epoch that far away, and tt and tc are both derived.)"""
    system = _hat3(monkeypatch)
    assert system.active_components["orbit"].epoch_modes == ["phase_tt"]
    assert system.active_components["orbit"].tc_epoch[0] != 0
    tc, tt, ecc, omega, cosi, period = _start(
        system,
        [
            "orbit.tc",
            "orbit.tt",
            "orbit.ecc",
            "orbit.omega",
            "orbit.cosi",
            "orbit.period",
        ],
    )
    expected = physics.tt_minus_tc(ecc, omega, cosi, period, xp=np)
    assert tt - tc == pytest.approx(expected, abs=1e-9)
    # ... and the start is the params file's seed: the tc seed survives
    # being re-expressed as a sampled tt.
    assert tc == pytest.approx(2454218.75893002, abs=1e-6)
    assert cosi == pytest.approx(0.06348728, abs=1e-8)
    assert ecc == pytest.approx(0.14033024**2 + 0.09205694**2, abs=1e-8)
    assert tt - tc == pytest.approx(expected, abs=1e-9)
