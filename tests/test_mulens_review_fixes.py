"""Tests for code-review fixes in the MulensModel Op layer and the
microlensing component/Instrument config validation."""

import logging
import warnings

import numpy as np
import pymc as pm
import pytensor.tensor as pt
import pytest

from conftest import _DummyComponent, _DummyConfigManager, _DummySystem
from exozippy.components.mulensing.lens import Lens
from exozippy.components.mulensing.mulensevent import MulensEvent
from exozippy.components.mulensing.mulensinstrument import (
    MulensInstrument,
    _BootstrapGeometry,
)
from exozippy.components.mulensing.op import (
    BinaryLensMagOp,
    MulensMagOp,
    VBMDirectMagOp,
    _build_binary_model,
    _build_pspl_model,
    _dev_skycoord,
    _MagGradOp,
)
from exozippy.config import ConfigManager, ProbedStart
from exozippy.run import KNOWN_SAMPLER_KEYS

COORDS = "270.0d -28.0d"


# ---------------------------------------------------------------------------
# Post-split config stubs (8.6.17)
#
# The pre-split `lens:` block became four components: `mulensevent` (one
# instance, every event-level option, the magnification dispatcher and the
# body-reference guards), `lens` (one entry per lens BODY, element 0 the
# masked primary), `source` (one entry per source body) and the body
# star/planet components.  `body:` references are resolved against the RAW
# system config when a component is constructed, so a stub ConfigManager has
# to carry one -- _DummyConfigManager alone no longer gets a mulens
# component built.
# ---------------------------------------------------------------------------

_STAR_NAMES = ["A", "B", "C", "D", "E", "F"]
_PLANET_NAMES = ["b", "c"]


class _MuConfigManager(_DummyConfigManager):
    """_DummyConfigManager plus the `system_config` that the body-reference
    parser reads (bodies.resolve_body_ref)."""

    def __init__(self, system_config):
        self.system_config = system_config
        self.user_params = {}


def _mu_config(n_star=2, n_planet=0, event=None, lens=None, source=None):
    """A minimal post-split microlensing system config.

    Bodies are referenced BY NAME, not by index: derive_body_names names
    each lens/source instance after the trailing segment of its `body:`
    ref, so index-form refs ('star.0', 'star.1') would hand two lens
    bodies the duplicate instance names '0' and '1' and Component.__init__
    would refuse the block.  The tuples the guards report are still
    (component, INDEX), so 'star.A' is ('star', 0), 'planet.b' is
    ('planet', 0), and the assertions below are unchanged.
    """
    cfg = {"star": [{"name": n} for n in _STAR_NAMES[:n_star]]}
    if n_planet:
        cfg["planet"] = [{"name": n} for n in _PLANET_NAMES[:n_planet]]
    cfg["mulensevent"] = [{}] if event is None else event
    cfg["lens"] = [{"body": "star.A"}] if lens is None else lens
    cfg["source"] = [{"body": "star.B"}] if source is None else source
    return cfg


def _make_event(**kwargs):
    """The MulensEvent of the config `_mu_config(**kwargs)` describes."""
    cfg = _mu_config(**kwargs)
    return MulensEvent(cfg["mulensevent"], _MuConfigManager(cfg))


def _make_lens(**kwargs):
    """The Lens of the config `_mu_config(**kwargs)` describes."""
    cfg = _mu_config(**kwargs)
    return Lens(cfg["lens"], _MuConfigManager(cfg))


def _bodies_system(n_star=2, n_planet=0):
    """A _DummySystem carrying just the body components the validators read.

    (_DummySystem is an empty namespace in the shared conftest; the mulens
    stubs the split needs are attached here, not there.)
    """
    system = _DummySystem()
    system.star = _DummyComponent(n_star)
    if n_planet:
        system.planet = _DummyComponent(n_planet)
    return system


def test_dev_skycoord_cache_distinguishes_same_length_arrays():
    """
    Given two observer-deviation arrays with the same number of epochs but
      different positions (e.g. ground and a satellite over one model grid),
    When both are passed through the same coordinate cache,
    Then each gets its own SkyCoord (the old length-keyed cache silently
      returned the first observer's coordinates for the second).
    """
    # Arrange
    cache = {}
    ground = np.zeros((5, 3))
    satellite = np.ones((5, 3))

    # Act
    coord_ground = _dev_skycoord(ground, cache)
    coord_sat = _dev_skycoord(satellite, cache)

    # Assert
    assert not np.allclose(
        coord_ground.cartesian.xyz.value, coord_sat.cartesian.xyz.value
    )
    assert _dev_skycoord(ground, cache) is coord_ground
    assert _dev_skycoord(satellite, cache) is coord_sat


def test_ephemeris_caches_key_on_bytes_not_on_a_hash():
    """
    Given the two observer-deviation caches in op.py,
    When their keys are inspected,
    Then the array's BYTES are in the key, not hash(bytes): a 64-bit siphash
      can collide, and the whole point of these caches is telling apart two
      same-shaped deviation arrays, so a collision would silently reuse the
      wrong observer's parallax deltas (review 2.6.4).
    """
    # Arrange
    cache = {}
    dev = np.arange(15, dtype=float).reshape(5, 3)
    op = VBMDirectMagOp(COORDS, n_companions=1)

    # Act
    _dev_skycoord(dev, cache)
    op._deltas(dev)

    # Assert
    for store in (cache, op._delta_cache):
        ((shape, blob),) = store.keys()
        assert shape == (5, 3)
        assert blob == dev.tobytes()


def test_pspl_model_floors_nonpositive_rho():
    """
    Given a finite-source PSPL parameter vector whose rho is 0
      (e.g. a transient sampler excursion or a bad initval),
    When the MulensModel is constructed,
    Then rho is floored to a small positive value instead of building an
      unphysical model.
    """
    # Arrange: [t_0, u_0, t_E, pi_E_N, pi_E_E, rho]
    p = np.array([2450000.0, 0.1, 20.0, 0.0, 0.0, 0.0])

    # Act -- an explicit finite-source method, not "auto_vbbl": with rho at
    # its floor, u_0 = 0.1 is far past the auto window's z = 99 edge
    # (op.YOO04_Z_MAX), and that branch builds a point source WITHOUT rho.
    model = _build_pspl_model(
        p, COORDS, "finite_source_LD_Yoo04", use_rho=True
    )

    # Assert
    assert float(model.parameters.rho) > 0


# Binary-lens parameter vectors: [t_0, u_0, t_E, pi_E_N, pi_E_E, (rho), s, q, alpha]
_P_BINARY_FS = np.array(
    [2450000.0, 0.1, 20.0, 0.0, 0.0, 1e-3, 1.2, 0.01, 30.0]
)
_P_BINARY_PS = np.array([2450000.0, 0.1, 20.0, 0.0, 0.0, 1.2, 0.01, 30.0])


def test_binary_method_selection_follows_finite_source_flag():
    """
    Given a binary-lens parameter vector,
    When the model is built with and without finite_source (use_rho),
    Then the finite-source method (VBM) is selected iff use_rho is True,
      independent of the runtime rho value, and the point-source case gets
      MulensModel's point-source method (asking VBBL for a rho-less model
      raises inside MulensModel).

    Note this asserts against the REAL model object, not a mocked
    set_magnification_methods -- the mock is what let the point-source
    "VBBL" selection ship broken.
    """
    # Act
    model_fs = _build_binary_model(
        _P_BINARY_FS, COORDS, "auto_vbbl", use_rho=True
    )
    model_ps = _build_binary_model(
        _P_BINARY_PS, COORDS, "auto_vbbl", use_rho=False
    )

    # Assert
    assert model_fs.methods[1] == "VBM"
    assert model_ps.methods[1] == "point_source"


def test_point_source_binary_model_yields_finite_magnifications():
    """
    Given a point-source binary lens (backend: mulensmodel, finite_source
      false),
    When magnifications are computed through the real MulensModel call path,
    Then they are finite and above 1 -- the old "VBBL" selection made
      MulensModel raise, which perform() turned into an all-NaN curve and
      hence -inf logp for every proposal.
    """
    # Arrange
    op = BinaryLensMagOp(COORDS, mag_method="auto_vbbl", use_rho=False)
    times = np.linspace(2449980.0, 2450020.0, 41)
    obs_pos = np.zeros((times.size, 3))
    outputs = [[None]]

    # Act
    op.perform(None, [_P_BINARY_PS, times, obs_pos], outputs)
    magnification = outputs[0][0]

    # Assert
    assert np.all(np.isfinite(magnification))
    assert np.all(magnification > 1.0)


def test_finite_source_binary_model_yields_finite_magnifications():
    """
    Given a finite-source binary lens (finite_source true, so VBM),
    When magnifications are computed through the real MulensModel call path,
    Then they are finite and above 1, and agree with the point-source result
      to rtol 1e-3 -- rho is small, so the finite-source signal is tiny but
      NOT zero.  (The original rtol 1e-4 was calibrated while the silent
      2-element magnification-methods list made "VBM" a no-op, so the
      "finite-source" curve WAS the point-source curve; with the dispatch
      fixed -- mulensing.md "Lens orbital motion" -- the two genuinely
      differ by ~3e-4 at the peak epochs, and that difference is the
      evidence the method now runs.)
    """
    # Arrange
    times = np.linspace(2449980.0, 2450020.0, 41)
    obs_pos = np.zeros((times.size, 3))
    op_fs = BinaryLensMagOp(COORDS, mag_method="auto_vbbl", use_rho=True)
    op_ps = BinaryLensMagOp(COORDS, mag_method="auto_vbbl", use_rho=False)
    out_fs, out_ps = [[None]], [[None]]

    # Act
    op_fs.perform(None, [_P_BINARY_FS, times, obs_pos], out_fs)
    op_ps.perform(None, [_P_BINARY_PS, times, obs_pos], out_ps)

    # Assert
    assert np.all(np.isfinite(out_fs[0][0]))
    assert np.all(out_fs[0][0] > 1.0)
    np.testing.assert_allclose(out_fs[0][0], out_ps[0][0], rtol=1e-3)
    # ... and the finite-source signal is nonzero: the methods actually ran.
    assert np.max(np.abs(out_fs[0][0] / out_ps[0][0] - 1.0)) > 1e-5


def test_mag_op_warns_once_when_falling_back_to_nan(caplog):
    """
    Given an Op configured with a magnification method MulensModel rejects,
    When perform() is called twice,
    Then both calls return NaN (so the sampler rejects the proposal) but a
      single WARNING naming the underlying error is logged -- the
      silent all-NaN fallback is what hid the point-source binary bug.
    """
    # Arrange
    op = BinaryLensMagOp(COORDS, mag_method="VBBL", use_rho=False)
    times = np.linspace(2449980.0, 2450020.0, 11)
    obs_pos = np.zeros((times.size, 3))
    first, second = [[None]], [[None]]

    # Act
    with caplog.at_level(logging.WARNING, logger="exozippy"):
        op.perform(None, [_P_BINARY_PS, times, obs_pos], first)
        op.perform(None, [_P_BINARY_PS, times, obs_pos], second)

    # Assert
    assert np.all(np.isnan(first[0][0]))
    assert np.all(np.isnan(second[0][0]))
    runtime = [r for r in caplog.records if r.levelname == "WARNING"]
    assert len(runtime) == 1
    assert "VBBL" in runtime[0].getMessage()


class _RaisingVBM:
    """A stand-in for the VBMicrolensing object that fails the way a broken
    backend does: every magnification call raises.  Real causes are a
    SetLensGeometry rejection, a SWIG ValueError, or API drift in a new
    wheel."""

    a1 = 0.0
    Tol = 1e-3
    RelTol = 0.0

    def _boom(self, *args, **kwargs):
        raise ValueError("SetLensGeometry: bad lens configuration")

    BinaryMag0 = BinaryMag2 = MultiMag0 = MultiMag2 = _boom
    SetLensGeometry = _boom


def test_vbm_direct_op_warns_once_when_the_backend_raises(caplog):
    """
    Given a VBMDirectMagOp whose VBMicrolensing backend raises on every call
      (a misconfigured/broken backend, not a bad proposal),
    When perform() is called twice with a perfectly ordinary parameter vector,
    Then both calls return NaN (so the proposal is rejected) AND a single
      WARNING naming the underlying error is logged -- silently
      returning all-NaN forever is how a default-backend binary fit runs to a
      garbage posterior with no message (review 2.6.1).
    """
    # Arrange
    op = VBMDirectMagOp(COORDS, n_companions=1, use_rho=False)
    op._vbm = _RaisingVBM()
    times = np.linspace(2449980.0, 2450020.0, 11)
    obs_pos = np.zeros((times.size, 3))
    first, second = [[None]], [[None]]

    # Act
    with caplog.at_level(logging.WARNING, logger="exozippy"):
        op.perform(None, [_P_BINARY_PS, times, obs_pos], first)
        op.perform(None, [_P_BINARY_PS, times, obs_pos], second)

    # Assert
    assert np.all(np.isnan(first[0][0]))
    assert np.all(np.isnan(second[0][0]))
    runtime = [r for r in caplog.records if r.levelname == "WARNING"]
    assert len(runtime) == 1
    assert "SetLensGeometry" in runtime[0].getMessage()
    assert "VBMDirectMagOp" in runtime[0].getMessage()


def test_vbm_direct_op_nonfinite_warning_does_not_silence_the_backend_one(
    caplog,
):
    """
    Given a VBMDirectMagOp that first sees a non-finite parameter vector and
      then hits a raising backend,
    When perform() is called for each in turn,
    Then BOTH are reported: the two failure modes have different fixes (fix
      the model vs. fix the install), so one warn-once flag would let a burst
      of NaN proposals permanently hide a broken backend.
    """
    # Arrange
    op = VBMDirectMagOp(COORDS, n_companions=1, use_rho=False)
    times = np.linspace(2449980.0, 2450020.0, 11)
    obs_pos = np.zeros((times.size, 3))
    nonfinite = _P_BINARY_PS.copy()
    nonfinite[1] = np.nan
    out = [[None]]

    # Act
    with caplog.at_level(logging.WARNING, logger="exozippy"):
        op.perform(None, [nonfinite, times, obs_pos], out)
        op._vbm = _RaisingVBM()
        op.perform(None, [_P_BINARY_PS, times, obs_pos], out)

    # Assert
    messages = [
        r.getMessage() for r in caplog.records if r.levelname == "WARNING"
    ]
    assert len(messages) == 2
    assert any("non-finite" in m for m in messages)
    assert any("SetLensGeometry" in m for m in messages)


# ---------------------------------------------------------------------------
# Gradient honesty on the Op path (reviews 1.6.3, 2.6.5)
# ---------------------------------------------------------------------------


def _mag_op_output(op, n_times=7):
    """Apply an Op to symbolic inputs and hand back (output, param vector)."""
    p = pt.dvector("p")
    times = pt.dvector("t")
    obs = pt.dmatrix("obs")
    return op(p, times, obs), p


@pytest.mark.parametrize(
    "op",
    [
        MulensMagOp(COORDS, mag_method="point_source"),
        BinaryLensMagOp(COORDS, mag_method="auto_vbbl", use_rho=False),
    ],
    ids=["pspl", "binary"],
)
def test_mulensmodel_op_refuses_to_be_differentiated(op):
    """
    Given a MulensModel-backed magnification Op,
    When a gradient is requested through it,
    Then it raises rather than quietly wiring a forward-difference _MagGradOp
      that burns N_params+1 full light curves per step for an O(eps) answer
      (review 2.6.5) -- the same refusal VBMDirectMagOp.pullback already makes.
    """
    # Arrange
    out, p = _mag_op_output(op)

    # Act / Assert
    with pytest.raises(NotImplementedError, match="no gradient"):
        pt.grad(pt.sum(out), p)


def test_vbm_direct_op_refuses_to_be_differentiated():
    """
    Given the default binary backend,
    When a gradient is requested through it,
    Then it raises -- pinned here beside the MulensModel Ops so the two
      backends cannot drift apart on this again.
    """
    # Arrange
    out, p = _mag_op_output(VBMDirectMagOp(COORDS, n_companions=1))

    # Act / Assert
    with pytest.raises(NotImplementedError, match="no gradient"):
        pt.grad(pt.sum(out), p)


def test_mag_grad_op_refuses_a_second_derivative():
    """
    Given _MagGradOp (the forward-difference gradient machinery, now reachable
      only if someone revives it),
    When a second derivative is requested,
    Then it RAISES rather than returning DisconnectedType: the output IS
      linear in the incoming cotangent, so "disconnected" would be a false
      claim handing back an absent gradient, while a Hessian built on a
      first-order finite difference is numerically meaningless anyway
      (review 1.6.3).
    """
    # Arrange
    grad_op = _MagGradOp(_build_pspl_model, COORDS, "point_source")
    p = pt.dvector("p")
    times = pt.dvector("t")
    obs = pt.dmatrix("obs")
    g = pt.dvector("g")
    out = grad_op(p, times, obs, g)

    # Act / Assert
    with pytest.raises(NotImplementedError, match="second derivative"):
        pt.grad(pt.sum(out), g)
    with pytest.raises(NotImplementedError, match="second derivative"):
        pt.grad(pt.sum(out), p)


def test_mag_grad_op_still_declares_the_cotangent_connected():
    """
    Given _MagGradOp,
    When its connection_pattern is read,
    Then the incoming cotangent is CONNECTED -- the output really is linear in
      it, and declaring it disconnected (the obvious way to "fix" the wrongly
      shaped VJP it used to return) would let pytensor skip pullback and hand
      back an absent gradient instead of the error above.
    """
    # Arrange
    grad_op = _MagGradOp(_build_pspl_model, COORDS, "point_source")

    # Act
    pattern = grad_op.connection_pattern(None)

    # Assert
    assert pattern[0] == [True]  # parameters
    assert pattern[3] == [True]  # incoming cotangent


def test_lens_rejects_missing_body_component():
    """
    Given a lens config referencing 'planet.b' while the system declares no
      planet component,
    When the body references are resolved,
    Then a clear ValueError is raised instead of an AttributeError deep in
      the model build.

    Post-split the guard fires one stage earlier than it used to: every
    `body:` reference is resolved against the raw system config when the
    component is constructed (bodies.resolve_body_ref), and
    MulensEvent._validate_bodies -- which inherited the pre-split
    Lens._validate_bodies -- repeats the check against the live components
    at registration.  Either way it is a named ValueError, which is what
    this pins.
    """
    # Arrange: no `planet:` block at all, so 'planet.b' resolves to nothing.
    cfg = _mu_config(n_star=2, lens=[{"body": "star.A"}, {"body": "planet.b"}])

    # Act / Assert
    with pytest.raises(ValueError, match="planet"):
        Lens(cfg["lens"], _MuConfigManager(cfg))


def test_lens_rejects_out_of_range_body_index():
    """
    Given a source config whose body index exceeds the number of configured
      star instances,
    When the body references are resolved,
    Then a ValueError naming the out-of-range reference is raised.

    Same relocation as the test above: the index-form ref is range-checked
    against the config block at construction, and again against the live
    component's n_elements in MulensEvent._validate_bodies.
    """
    # Arrange
    cfg = _mu_config(n_star=2, source=[{"body": "star.5"}])

    # Act / Assert
    with pytest.raises(ValueError, match="out of range") as excinfo:
        MulensEvent(cfg["mulensevent"], _MuConfigManager(cfg))
    assert "star.5" in str(excinfo.value), (
        "the offending reference must be named"
    )


def test_lens_rejects_a_non_star_primary_body():
    """
    Given a lens config whose PRIMARY (first) lens body is a planet,
    When register_parameters validates the body references,
    Then a ValueError explains that the primary must be a star and points at
      the workaround.

    This config used to build happily and be silently wrong: the lens maps
    carry only an index and every primary-side dependency is hard-coded to
    the star component (star.mass[primary_lens_map],
    star.distance[lens_map], star.pm_*[lens_map]).  Measured on
    examples/ob08092, a planet primary produced a theta_E bit-identical to
    the star's, responding to that star's mass and completely insensitive
    to the planet's -- a fit that finishes and reports a lens mass which
    never entered the likelihood.  The guard moved to MulensEvent with the
    split; the physics argument is unchanged.
    """
    # Arrange
    event = _make_event(
        n_star=1,
        n_planet=1,
        lens=[{"body": "planet.b"}],
        source=[{"body": "star.A"}],
    )
    system = _bodies_system(n_star=1, n_planet=1)

    # Act / Assert
    with pytest.raises(ValueError, match="primary") as excinfo:
        event.register_parameters(system)
    message = str(excinfo.value)
    assert "planet.0" in message, "the offending entry must be named"
    assert "must be a star" in message
    assert "logmass" in message, "the workaround must be spelled out"


def test_lens_accepts_a_planet_companion_behind_a_star_primary():
    """
    Given the standard binary-lens topology (star primary, planet companion),
    When register_parameters validates the body references,
    Then no error is raised -- the primary-type guard must not touch the
      companion slots, whose mass dependencies already carry the component
      type.

    ``lens_bodies`` is a FLAT list of bodies now (one `lens:` entry each)
    rather than the pre-split per-event nesting, so the assertion drops one
    level of indexing; the content is the same.
    """
    # Arrange
    event = _make_event(
        n_star=2,
        n_planet=1,
        lens=[{"body": "star.A"}, {"body": "planet.b"}],
        source=[{"body": "star.B"}],
    )
    system = _bodies_system(n_star=2, n_planet=1)

    # Act
    event._validate_bodies(system)

    # Assert
    assert event.lens_bodies == [("star", 0), ("planet", 0)]
    assert event.n_companions == 1


def test_lens_accepts_a_stellar_companion_and_a_plain_single_star_lens():
    """
    Given a stellar-binary lens and a plain single-star PSPL lens,
    When the body references are validated,
    Then neither raises (the guard is scoped to a non-star PRIMARY only).
    """
    # Arrange
    system = _bodies_system(n_star=3)

    binary = _make_event(
        n_star=3,
        lens=[{"body": "star.A"}, {"body": "star.B"}],
        source=[{"body": "star.C"}],
    )
    # The single-lens case: pre-split this was the legacy lens_ndx/source_ndx
    # default, which the split removed (every body is an explicit entry).
    single = _make_event(
        n_star=3, lens=[{"body": "star.A"}], source=[{"body": "star.B"}]
    )

    # Act / Assert
    binary._validate_bodies(system)
    single._validate_bodies(system)
    assert single.lens_bodies == [("star", 0)]


def test_lens_rejects_a_non_star_source_body():
    """
    Given a lens config whose source body is a planet,
    When register_parameters validates the body references,
    Then a ValueError explains that a source must be a star, names the star
      that would otherwise have been modeled, and gives the workaround.

    The source-side maps are index-only exactly like the lens ones
    (MulensEvent.source_map, Source.star_map) and the whole source-side
    chain resolves through the star component (star.distance[source_map],
    star.pm_*[source_map], star.radius, the Op's frozen star.ra/dec), so
    the failure mode is identical to the lens-primary one.

    NOTE (post-split): the message no longer names the star that would
    otherwise have been modeled, so the second assertion below FAILS.  That
    clause was deliberate -- it is what tells the user which body the
    silently-wrong fit was actually using -- and restoring it belongs in
    MulensEvent._validate_bodies, not here.
    """
    # Arrange
    event = _make_event(
        n_star=1,
        n_planet=1,
        lens=[{"body": "star.A"}],
        source=[{"body": "planet.b"}],
    )
    system = _bodies_system(n_star=1, n_planet=1)

    # Act / Assert
    with pytest.raises(ValueError, match="must be a") as excinfo:
        event.register_parameters(system)
    message = str(excinfo.value)
    assert "planet.0" in message, "the offending entry must be named"
    assert "star.0" in message, "name the star that would be modeled instead"
    assert "logmass" in message, "the workaround must be spelled out"


def test_lens_rejects_a_non_star_body_in_a_second_source_slot():
    """
    Given a binary-source (2S) config whose SECOND source body is a planet,
    When the body references are validated,
    Then it is rejected too -- unlike the lens side, there is no companion
      position where a non-star body is meaningful: every source body is an
      independently monitored luminous star.
    """
    # Arrange
    event = _make_event(
        n_star=2,
        n_planet=1,
        lens=[{"body": "star.A"}],
        source=[{"body": "star.B"}, {"body": "planet.b"}],
    )
    system = _bodies_system(n_star=2, n_planet=1)

    # Act / Assert
    with pytest.raises(ValueError, match="source body 'planet.0'"):
        event._validate_bodies(system)


def test_lens_accepts_multiple_star_sources():
    """
    Given a binary-source (2S) config whose sources are both stars,
    When the body references are validated,
    Then no error is raised and both source slots survive.
    """
    # Arrange
    event = _make_event(
        n_star=3,
        lens=[{"body": "star.A"}],
        source=[{"body": "star.B"}, {"body": "star.C"}],
    )
    system = _bodies_system(n_star=3)

    # Act
    event._validate_bodies(system)

    # Assert
    assert event.source_bodies == [("star", 1), ("star", 2)]
    assert event.n_sources == 2


def test_omitted_sources_key_with_one_star_is_caught_not_silent():
    """
    Given a config that omits the source bodies entirely,
    When the microlensing components are constructed,
    Then the omission is caught with a message naming the missing block.

    Recorded pre-split because the default was easy to trip SILENTLY:
    'sources' defaulted to [("star", source_ndx)] with source_ndx = 1, i.e.
    the SECOND star, so a one-star config only failed downstream through
    the out-of-range check.  That default is gone -- every source body is
    now an explicit `source:` entry -- so the specific out-of-range
    mechanism this test pinned has NO post-split equivalent.  What survives
    is the property the fix was really about: an omitted source is refused,
    not silently assumed.
    """
    # Arrange
    cfg = _mu_config(n_star=1, lens=[{"body": "star.A"}])
    del cfg["source"]

    # Act / Assert
    with pytest.raises(ValueError, match="must also declare") as excinfo:
        MulensEvent(cfg["mulensevent"], _MuConfigManager(cfg))
    assert "source" in str(excinfo.value)


def test_lens_rejects_a_body_that_is_both_lens_and_source():
    """
    Given a config listing the same star as both the lens and the source,
    When the body references are validated,
    Then a ValueError explains that they must be distinct objects and why.

    pi_rel = 1000/d_L - 1000/d_S is identically 0 for one body, so theta_E
    collapses onto its floor and the likelihood is NaN from the first
    evaluation -- which otherwise surfaces as a baffling sampler-init
    failure far from the config line that caused it.
    """
    # Arrange
    event = _make_event(
        n_star=2, lens=[{"body": "star.A"}], source=[{"body": "star.A"}]
    )
    system = _bodies_system(n_star=2)

    # Act / Assert
    with pytest.raises(ValueError, match="BOTH a lens body") as excinfo:
        event._validate_bodies(system)
    message = str(excinfo.value)
    assert "star.0" in message
    assert "pi_rel" in message and "NaN" in message


def test_lens_rejects_self_lensing_via_the_legacy_ndx_keys():
    """
    Given the legacy spelling lens_ndx / source_ndx,
    When the lens block is parsed,
    Then it is refused as a pre-v0.1.0 spelling, by name.

    The fix this pinned -- the legacy keys normalized into lens_bodies/
    source_bodies in __init__, so ONE self-lensing check covered both
    spellings -- has no post-split equivalent: ruling R3 makes the split a
    hard break and leaves exactly one spelling, which the test above pins.
    What is kept here is the half that still means something: the dead
    spelling fails loudly and is named as pre-v0.1.0 rather than silently
    ignored, which is what a half-migrated config actually does
    (bodies.body_entries).
    """
    # Arrange
    cfg = _mu_config(
        n_star=2, lens=[{"lens_ndx": 0}], source=[{"source_ndx": 0}]
    )

    # Act / Assert
    with pytest.raises(ValueError, match="pre-v0.1.0") as excinfo:
        Lens(cfg["lens"], _MuConfigManager(cfg))
    assert "lens_ndx" in str(excinfo.value)


def test_lens_rejects_overlap_with_a_second_source_body():
    """
    Given a binary-source (2S) config where the lens star also appears in
      the SECOND source slot,
    When the body references are validated,
    Then the overlap is caught: the check compares the whole lists, not
      just the primary slots.
    """
    # Arrange
    event = _make_event(
        n_star=3,
        lens=[{"body": "star.A"}, {"body": "star.B"}],
        source=[{"body": "star.C"}, {"body": "star.A"}],
    )
    system = _bodies_system(n_star=3)

    # Act / Assert
    with pytest.raises(ValueError, match="'star.0' is listed as BOTH"):
        event._validate_bodies(system)


def test_distinct_lens_and_source_bodies_are_accepted():
    """
    Given ordinary configs (single-star PSPL, an explicit binary lens, and a
      2S source list) where no body is shared,
    When the body references are validated,
    Then nothing is raised.
    """
    # Arrange
    system = _bodies_system(n_star=4, n_planet=1)
    topologies = [
        # single-star PSPL (the pre-split legacy lens_ndx/source_ndx default)
        ([{"body": "star.A"}], [{"body": "star.B"}]),
        # binary lens with a planet companion
        ([{"body": "star.A"}, {"body": "planet.b"}], [{"body": "star.B"}]),
        # 2S: two source bodies
        ([{"body": "star.A"}], [{"body": "star.B"}, {"body": "star.C"}]),
    ]

    # Act / Assert
    for lens_bodies, source_bodies in topologies:
        _make_event(
            n_star=4, n_planet=1, lens=lens_bodies, source=source_bodies
        )._validate_bodies(system)


def test_lens_rejects_malformed_body_reference():
    """
    Given a body reference without an instance ('planet' instead of
      'planet.b'),
    When the Lens component parses its config,
    Then a ValueError explaining the expected format is raised.
    """
    cfg = _mu_config(n_star=2, lens=[{"body": "planet"}])
    with pytest.raises(ValueError, match="body reference"):
        Lens(cfg["lens"], _MuConfigManager(cfg))


def test_lens_rejects_multiple_events():
    """
    Given two mulensevent entries (two independent event geometries),
    When the MulensEvent component is constructed,
    Then a ValueError states that only one event may be modeled at a time
      (instead of downstream code silently fitting all data with event 0).

    The guard moved to the event component with the split -- which is also
    where it now belongs: multiple lens or source BODIES are ordinary
    entries of the `lens:`/`source:` lists, and it is a second EVENT that
    is refused.
    """
    with pytest.raises(ValueError, match="one lensing event"):
        _make_event(n_star=2, event=[{}, {}])


def test_n_lens_bodies_are_accepted_and_sized_per_companion():
    """
    Given a lens config with three lens bodies (one primary + two companions),
    When the Lens registers its parameters,
    Then construction succeeds (no triple-lens rejection) and the companion
      geometry parameters s/xalpha/yalpha cover exactly the two companions.

    Post-split those vectors are FULL-LENGTH -- one entry per lens BODY --
    with element 0, the primary, masked INACTIVE (manifest role 4), rather
    than the pre-split shape (n_companions,).  So "sized per companion" is
    now spelled as the mask, and the off-by-one it creates is the one to
    watch: companion slot j is lens element j+1.
    """
    # Arrange
    lens = _make_lens(
        n_star=2,
        n_planet=2,
        lens=[{"body": "star.A"}, {"body": "planet.b"}, {"body": "planet.c"}],
        source=[{"body": "star.B"}],
    )
    system = _bodies_system(n_star=2, n_planet=2)

    # Act
    lens.register_parameters(system)

    # Assert
    assert lens.n_companions == 2
    for name in ("s", "xalpha", "yalpha"):
        np.testing.assert_array_equal(
            lens.manifest[name]["mask"],
            [False, True, True],
            err_msg=f"{name} must be active on the two companions only",
        )


def test_triple_lens_mulensmodel_backend_fails_loudly():
    """
    Given a lens with three bodies and backend: mulensmodel (which caps the
      lens side at binary),
    When get_magnification_op is called,
    Then a NotImplementedError names the backend limitation instead of
      silently computing a binary-lens magnification.

    The default vbm_direct backend supports 3+ bodies via VBMicrolensing
    MultiMag2 (see test_vbm_direct_vs_mulensmodel.py).
    """
    event = _make_event(
        n_star=2,
        n_planet=2,
        event=[{"backend": "mulensmodel"}],
        lens=[{"body": "star.A"}, {"body": "planet.b"}, {"body": "planet.c"}],
        source=[{"body": "star.B"}],
    )
    with pytest.raises(NotImplementedError, match="backend"):
        event.get_magnification_op(None, None, None, index=0)


def test_lens_backend_defaults_to_vbm_direct_and_validates():
    """
    Given a mulensevent block without a backend key,
    When the component is constructed,
    Then backend defaults to 'vbm_direct'; an unknown backend raises.
    """
    binary = dict(
        n_star=2,
        n_planet=1,
        lens=[{"body": "star.A"}, {"body": "planet.b"}],
        source=[{"body": "star.B"}],
    )
    assert _make_event(**binary).backend == "vbm_direct"

    with pytest.raises(ValueError, match="backend"):
        _make_event(event=[{"backend": "nope"}], **binary)


def _geometry(values, n_src=1, n_companions=0):
    """A flux-bootstrap geometry reader whose informed starts are `values`
    (user units, at user rank) and every other probed path not derivable --
    what ``MulensInstrument._probe_bootstrap_geometry`` hands the bootstrap."""
    paths = [
        "mulensevent.0.t_E",
        "mulensevent.0.pi_E_N",
        "mulensevent.0.pi_E_E",
    ]
    for j in range(n_src):
        paths += [f"source.{j}.t_0", f"source.{j}.u_0", f"source.{j}.rho"]
    if n_companions:
        paths += ["lens.1.s", "lens.1.log_s", "lens.1.q", "lens.1.alpha"]
    unknown = set(values) - set(paths)
    assert not unknown, f"not a probed path: {unknown}"
    # Every microlensing model has a pi_E start, and the bootstrap reads it
    # informed or not (_BootstrapGeometry.START_PATHS): a defaults-rank zero
    # unless the test gives one.
    values = {
        "mulensevent.0.pi_E_N": None,
        "mulensevent.0.pi_E_E": None,
        **values,
    }
    probed = {
        p: ProbedStart(p, 0.0, 0.0, 20, "default")
        for p in ("mulensevent.0.pi_E_N", "mulensevent.0.pi_E_E")
        if values[p] is None
    }
    values = {p: v for p, v in values.items() if v is not None}
    probed.update(
        {
            p: (
                ProbedStart(p, values[p], values[p], 100, "user")
                if p in values
                else ProbedStart(p, None, None, None, "not derivable")
            )
            for p in paths
            if p not in probed
        }
    )
    return _BootstrapGeometry(probed, n_companions=n_companions)


class _FluxBootstrapConfigManager(_DummyConfigManager):
    """The stub plus a REAL ``resolve``: the flux bootstrap reads q_source's
    declared start and bounds through it (review 2.6.23), and a stub that
    hand-copied those numbers would test the copy, not defaults.yaml.  The
    resolver sees the stub's own user_params, so a test can widen a bound."""

    def __init__(self):
        self.user_params = {}
        self.hints = {}

    def add_hint(self, path, value, rank=None):
        self.hints[path] = (value, rank)

    def resolve(self, *args, **kwargs):
        return ConfigManager(dict(self.user_params)).resolve(*args, **kwargs)


def _flux_bootstrap_inst(n_sources=1):
    """A bare MulensInstrument with just what _estimate_flux_components reads."""
    inst = MulensInstrument.__new__(MulensInstrument)
    inst.config = [{"file": "synthetic"}]
    inst.names = ["0"]
    inst._n_sources = n_sources
    inst.config_manager = _FluxBootstrapConfigManager()
    return inst


def _make_inst_with_q_source_data(
    n=870,
    t0=2458554.89,
    u0=0.143,
    tE=18.17,
    f_baseline=0.62,
    A_peak=6.0,
    peak_width=5,
):
    """Return a MulensInstrument whose _estimate_flux_components can be called.

    The synthetic light curve has f_baseline everywhere except for `peak_width`
    consecutive points near t_0 which are set to f_baseline * A_peak, simulating
    a sharp caustic crossing.  The bootstrap consumes flux directly (the whole
    component fits in flux now), so the curve is handed over as-is.
    """
    inst = _flux_bootstrap_inst()
    # Post-split paths: the per-source trajectory (t_0, u_0) is on `source`,
    # the event-level scalars (t_E, pi_E_*) on the one-instance
    # `mulensevent`.  The bootstrap reads them through the probed geometry
    # (config.md, "Reading a start before stage 4"), not user_params.
    inst.geometry = _geometry(
        {
            "source.0.t_0": t0,
            "source.0.u_0": u0,
            "mulensevent.0.t_E": tE,
            "mulensevent.0.pi_E_N": 0.0,
            "mulensevent.0.pi_E_E": 0.0,
        }
    )

    t = np.linspace(t0 - 40, t0 + 40, n)
    flux = np.full(n, f_baseline)
    # sharp caustic peak: `peak_width` points near t_0 boosted to A_peak * f_baseline
    peak_mask = np.abs(t - t0) < (peak_width * (t[1] - t[0]))
    flux[peak_mask] = f_baseline * A_peak
    xyz = np.zeros((n, 3))
    return inst, t, flux, xyz


def _pspl(t, t0, u0, tE):
    tau = (t - t0) / tE
    u = np.sqrt(u0**2 + tau**2)
    return (u**2 + 2.0) / (u * np.sqrt(u**2 + 4.0))


def _pspl_inst(f_source, f_blend):
    """The single-source stub, with an EXACT PSPL light curve
    f_source * A(t) + f_blend along the stub's own seeded trajectory."""
    inst, t, _flux, xyz = _make_inst_with_q_source_data()
    flux = f_source * _pspl(t, 2458554.89, 0.143, 18.17) + f_blend
    return inst, t, flux, xyz


def test_q_source_estimate_pspl_broad_peak():
    """
    Given an unblended PSPL light curve,
    When _estimate_flux_components runs,
    Then q_source is 1 -- the true split, not the old [0.05, 0.95] clip's
      0.95 (review 2.6.23).
    """
    inst, t, f, xyz = _pspl_inst(f_source=0.62, f_blend=0.0)
    f_total, q, _q_flux = inst._estimate_flux_components(
        t, f, xyz, 0.0, 0.0, 0, inst.geometry
    )
    assert f_total == pytest.approx(0.62, rel=1e-9)
    assert q == pytest.approx(1.0, abs=1e-9)


def test_bootstrap_recovers_a_negative_blend():
    """
    Given a PSPL light curve with a NEGATIVE blend (difference imaging,
      over-subtracted crowding),
    When the flux bootstrap runs,
    Then it recovers that blend and the q_source > 1 it implies -- the solve
      used to force f_blend >= 0 (NNLS on the ones column) and clip q_source
      to 0.95, while the flux likelihood and defaults.yaml treat a negative
      blend as first class (review 2.6.23).
    """
    # Arrange
    f_source, f_blend = 1.0, -0.3
    inst, t, flux, xyz = _pspl_inst(f_source, f_blend)

    # Act
    f_total, q_source, _q_flux = inst._estimate_flux_components(
        t, flux, xyz, 0.0, 0.0, 0, inst.geometry
    )

    # Assert
    assert f_total == pytest.approx(f_source + f_blend, rel=1e-9)
    assert q_source == pytest.approx(f_source / (f_source + f_blend), rel=1e-9)
    assert f_total * (1.0 - q_source) == pytest.approx(f_blend, rel=1e-9)


def test_multisource_bootstrap_recovers_a_negative_blend():
    """
    Given a two-source light curve with a negative blend,
    When the flux bootstrap runs,
    Then both source fluxes stay non-negative and the blend comes out
      negative, as it is (review 2.6.23).
    """
    f_blend, f_src = -0.2, (0.6, 0.2)
    inst, t, flux, xyz = _make_2s_inst(f_blend=f_blend, f_src=f_src)

    f_total, q_source, _q_flux = inst._estimate_flux_components(
        t, flux, xyz, 0.0, 0.0, 0, inst.geometry
    )

    assert f_total == pytest.approx(sum(f_src) + f_blend, rel=1e-6)
    assert f_total * (1.0 - q_source) == pytest.approx(f_blend, rel=1e-5)


def test_bootstrap_q_source_clips_only_to_the_declared_bounds(caplog):
    """
    Given a light curve whose free-blend split implies q_source = 1/0.7,
      inside the defaults.yaml bounds,
    When the flux bootstrap runs, once at the defaults.yaml bounds and once
      under a user's tighter upper bound of 1.2,
    Then the first passes the split through untouched, and the second -- the
      bound read through resolve, not a hand copy -- clips to 1.2 with a
      warning (a start outside two finite bounds is fatal at build).
    """
    # Arrange
    inst, t, flux, xyz = _pspl_inst(f_source=1.0, f_blend=-0.3)

    # Act
    _f, q_default, _qf = inst._estimate_flux_components(
        t, flux, xyz, 0.0, 0.0, 0, inst.geometry
    )
    inst.config_manager.user_params["mulensinstrument.0.q_source"] = {
        "upper": 1.2
    }
    with caplog.at_level("WARNING"):
        _f, q_tight, _qf = inst._estimate_flux_components(
            t, flux, xyz, 0.0, 0.0, 0, inst.geometry
        )

    # Assert
    assert q_default == pytest.approx(1.0 / 0.7, rel=1e-9)
    assert q_tight == 1.2
    assert "outside its declared bounds [0, 1.2]" in caplog.text


def test_bootstrap_without_a_positive_source_flux_warns_naming_the_file(
    caplog,
):
    """
    Given a light curve that DIMS where the seeded magnification peaks (the
      seeded geometry does not describe this band),
    When the flux bootstrap runs,
    Then it warns naming the file and takes the DECLARED q_source start --
      it used to return q_source 0.95 without a word (review 2.6.23).
    """
    # Arrange
    inst, t, flux, xyz = _pspl_inst(f_source=-0.3, f_blend=1.0)
    declared_start = inst._q_source_declared(0)[0]

    # Act
    with caplog.at_level("WARNING"):
        f_total, q_source, _q_flux = inst._estimate_flux_components(
            t, flux, xyz, 0.0, 0.0, 0, inst.geometry
        )

    # Assert
    assert q_source == declared_start
    assert f_total == pytest.approx(
        MulensInstrument._baseline_flux_fallback(flux)
    )
    assert "[synthetic] flux bootstrap" in caplog.text
    assert "f_source = 0" in caplog.text


def test_peak_only_light_curve_re_solves_with_the_blend_held_nonnegative(
    caplog,
):
    """
    Given a light curve with NO baseline coverage (every epoch magnified
      >= 4x) whose free-blend split has a non-positive total,
    When the flux bootstrap runs,
    Then it warns naming the file and re-solves with the blend held >= 0,
      rather than taking the data median -- for peak-only data that is the
      MAGNIFIED flux, an order of magnitude above the baseline (ob09020's
      and ob07224's follow-up files).
    """
    # Arrange -- keep only the epochs within the A >= 4 core.
    inst, t, _flux, xyz = _make_inst_with_q_source_data()
    A = _pspl(t, 2458554.89, 0.143, 18.17)
    core = A >= 4.0
    t, xyz, A = t[core], xyz[core], A[core]
    flux = 1.0 * A - 1.5  # free split: f_s = 1, f_b = -1.5, total -0.5

    # Act
    with caplog.at_level("WARNING"):
        f_total, q_source, _q_flux = inst._estimate_flux_components(
            t, flux, xyz, 0.0, 0.0, 0, inst.geometry
        )

    # Assert
    assert "[synthetic] flux bootstrap: with the blend free" in caplog.text
    assert q_source == pytest.approx(1.0)  # the blend sits at its floor, 0
    assert 0.0 < f_total < np.median(flux) / 5.0


def test_user_f_source_and_f_blend_reach_the_q_source_hint_unclipped():
    """
    Given explicit f_source = 0.99 and f_blend = 0.01 entries,
    When the bootstrap runs and register_parameters pushes its hints,
    Then the q_source hint is 0.99 -- a ratio of two user statements was
      clipped to [0.05, 0.95], so the stated 0.99 started at 0.95 and no
      engine relation back-solves instrument fluxes to put it back
      (review 2.6.10).
    """
    # Arrange
    inst, t, flux, xyz = _make_inst_with_q_source_data()
    inst.config_manager.user_params["mulensinstrument.0.f_source"] = {
        "initval": 0.99
    }
    inst.config_manager.user_params["mulensinstrument.0.f_blend"] = {
        "initval": 0.01
    }
    inst.n_elements = 1
    inst._load_gp_config()
    inst._load_likelihood_config()
    inst.total_detrend_cols = 0

    # Act
    f_total, q_source, _q_flux = inst._estimate_flux_components(
        t, flux, xyz, 0.0, 0.0, 0, inst.geometry
    )
    inst.fs_init = [f_total]
    inst.q_source_init = [q_source]
    inst.register_parameters(_DummySystem())

    # Assert
    hint, _rank = inst.config_manager.hints["mulensinstrument.0.q_source"]
    assert hint == pytest.approx(0.99, rel=1e-12)
    f_blend_hint, _ = inst.config_manager.hints["mulensinstrument.0.f_blend"]
    assert f_blend_hint == pytest.approx(0.01, rel=1e-9)


def test_flux_total_estimate_sharp_caustic_crossing():
    """
    Given a binary-lens light curve with a sharp caustic crossing where the
    true peak spans only a handful of data points (peak_width=5 out of 870),
    When _estimate_flux_components runs,
    Then f_total is within a factor of 2 of the true baseline flux.

    Note: q_source is underestimated for sharp binary caustics because the
    PSPL model used in the NNLS sees high A values at non-caustic near-peak
    times with baseline flux, driving f_source down.  f_total remains
    well-constrained because the sum f_source + f_blend ≈ f_baseline.
    """
    f_baseline = 0.62
    inst, t, f, xyz = _make_inst_with_q_source_data(
        A_peak=6.0, peak_width=5, f_baseline=f_baseline
    )
    ra, dec = 0.0, 0.0
    f_total, _q, _q_flux = inst._estimate_flux_components(
        t, f, xyz, ra, dec, 0, inst.geometry
    )
    assert 0.5 * f_baseline < f_total < 2.0 * f_baseline, (
        f"f_total should be within 2x of the true baseline {f_baseline:.3f}; "
        f"got {f_total:.3f}."
    )


def _make_2s_inst(f_blend=0.4, f_src=(0.6, 0.2), n=400):
    """A two-source instrument whose synthetic flux is exactly
    f_src[0]*A_0 + f_src[1]*A_1 + f_blend, so the bootstrap has a right
    answer to be measured against."""
    t0a, t0b, u0, tE = 2458554.89, 2458560.0, 0.3, 18.17
    inst = _flux_bootstrap_inst(n_sources=2)
    # Post-split: the SECOND source track is source.1.* (a second `source:`
    # body), and t_E is one event-level scalar shared by both tracks -- the
    # pre-split lens.1.t_E entry has no successor.
    inst.geometry = _geometry(
        {
            "source.0.t_0": t0a,
            "source.0.u_0": u0,
            "source.1.t_0": t0b,
            "source.1.u_0": 0.15,
            "mulensevent.0.t_E": tE,
            "mulensevent.0.pi_E_N": 0.0,
            "mulensevent.0.pi_E_E": 0.0,
        },
        n_src=2,
    )

    t = np.linspace(t0a - 40, t0a + 40, n)

    def pspl(t0_, u0_):
        tau = (t - t0_) / tE
        u = np.sqrt(u0_**2 + tau**2)
        return (u**2 + 2.0) / (u * np.sqrt(u**2 + 4.0))

    flux = f_src[0] * pspl(t0a, u0) + f_src[1] * pspl(t0b, 0.15) + f_blend
    return inst, t, flux, np.zeros((n, 3))


def _user_flux(inst, **entries):
    """Write params-file flux entries for light curve 0 (index form)."""
    for param, val in entries.items():
        inst.config_manager.user_params[f"mulensinstrument.0.{param}"] = {
            "initval": val
        }


@pytest.mark.parametrize(
    "entries",
    [
        {"log_f_total": 0.1, "q_source": 0.4},
        # Per-seed lists: the user's start at EVERY seed; seed 0 is returned.
        {"log_f_total": [0.1, 0.3], "q_source": [0.4, 0.6]},
    ],
    ids=["scalar", "per_seed_list"],
)
def test_bootstrap_skips_a_file_whose_flux_starts_the_user_gave(
    caplog, entries
):
    """
    Given a 1L1S light curve the seeded magnification cannot describe (it
      DIMS at the peak, so the bootstrap warns "f_source = 0" on it), whose
      log_f_total and q_source the params file gives,
    When the flux bootstrap runs,
    Then it emits no warning and returns the user's seed-0 starts: those
      entries outrank its answer at every seed, and its warnings asked the
      user for starts already given (review 1.6.20; ob09020's six
      unfiltered follow-up files).
    """
    # Arrange
    inst, t, flux, xyz = _pspl_inst(f_source=-0.3, f_blend=1.0)
    _user_flux(inst, **entries)

    # Act
    with caplog.at_level("DEBUG", logger="exozippy"):
        f_total, q_source, q_flux = inst._estimate_flux_components(
            t, flux, xyz, 0.0, 0.0, 0, inst.geometry
        )

    # Assert
    assert not [r for r in caplog.records if r.levelname == "WARNING"]
    assert "flux bootstrap skipped" in caplog.text
    assert (f_total, q_source, q_flux) == (10.0**0.1, 0.4, 1.0)


@pytest.mark.parametrize(
    "entries",
    [{}, {"q_source": 0.4}, {"log_f_total": 0.1}],
    ids=["none", "q_source_only", "log_f_total_only"],
)
def test_bootstrap_still_runs_and_warns_without_every_user_flux_start(
    caplog, entries
):
    """
    Given the same light curve with no flux starts, or only one of
      log_f_total and q_source,
    When the flux bootstrap runs,
    Then it still solves and still warns that no positive source flux
      survives -- a partial entry leaves a start for it to supply.
    """
    # Arrange
    inst, t, flux, xyz = _pspl_inst(f_source=-0.3, f_blend=1.0)
    _user_flux(inst, **entries)

    # Act
    with caplog.at_level("DEBUG", logger="exozippy"):
        inst._estimate_flux_components(
            t, flux, xyz, 0.0, 0.0, 0, inst.geometry
        )

    # Assert
    assert (
        "[synthetic] flux bootstrap: fitting the seeded point-lens"
        in caplog.text
    )
    assert "f_source = 0" in caplog.text
    assert "flux bootstrap skipped" not in caplog.text


def test_two_source_bootstrap_needs_the_flux_ratio_too_to_skip():
    """
    Given a two-source light curve whose log_f_total and q_source the user
      gives,
    When the flux bootstrap runs without, then with, a user q_flux,
    Then the first still solves (its q_flux is the bootstrap's estimate,
      f_s2/f_s1 = 1/3) and the second returns the user's starts: with two
      sources the flux ratio is one of the file's sampled flux starts.
    """
    # Arrange
    inst, t, flux, xyz = _make_2s_inst(f_blend=0.4, f_src=(0.6, 0.2))
    _user_flux(inst, log_f_total=0.1, q_source=0.4)

    # Act
    _f, _q, q_flux_boot = inst._estimate_flux_components(
        t, flux, xyz, 0.0, 0.0, 0, inst.geometry
    )
    _user_flux(inst, q_flux=0.7)
    user = inst._estimate_flux_components(
        t, flux, xyz, 0.0, 0.0, 0, inst.geometry
    )

    # Assert
    assert q_flux_boot == pytest.approx(0.2 / 0.6, rel=1e-4)
    assert user == (10.0**0.1, 0.4, 0.7)


@pytest.mark.parametrize("n_companions", [0, 1, 2])
def test_no_source_flux_warning_names_a_point_lens_proxy(caplog, n_companions):
    """
    Given the light curve that dims at the peak, and an event with 0, 1 or 2
      companion lenses whose geometry the bootstrap cannot read (an s/alpha
      only a keplerian orbit produces, as in ob09020),
    When the flux bootstrap fits its point-lens columns,
    Then for a point-lens event the warning still blames the seed, and with
      companions it says the point lens is a PROXY that omits them, so
      "f_source = 0" says little about the seed (review 1.6.20).
    """
    # Arrange
    inst, t, flux, xyz = _pspl_inst(f_source=-0.3, f_blend=1.0)
    geometry = _geometry(
        {
            "source.0.t_0": 2458554.89,
            "source.0.u_0": 0.143,
            "mulensevent.0.t_E": 18.17,
        },
        n_companions=n_companions,
    )
    proxy = n_companions > 0

    # Act
    with caplog.at_level("WARNING"):
        inst._estimate_flux_components(t, flux, xyz, 0.0, 0.0, 0, geometry)

    # Assert
    assert "f_source = 0" in caplog.text
    assert ("only a proxy" in caplog.text) is proxy
    assert ("probably does not describe this file" in caplog.text) is (
        not proxy
    )
    if n_companions == 2:
        assert "all 2 of its companion lenses" in caplog.text


def test_multisource_bootstrap_honors_a_user_f_blend():
    """
    Given a two-source light curve and a params entry pinning f_blend,
    When the flux bootstrap runs,
    Then f_total - f_source equals that entry exactly: a user blend is a
      statement, not a starting guess.  The multi-source branch used to leave
      the constant column in the NNLS design and never read f_blend_user at
      all, so log_f_total and q_source were seeded from an estimate that
      contradicted the user (review 1.6.2).
    """
    # Arrange
    f_blend, f_src = 0.4, (0.6, 0.2)
    inst, t, flux, xyz = _make_2s_inst(f_blend=f_blend, f_src=f_src)
    # Deliberately NOT the truth: a wrong-but-pinned blend is what exposes
    # whether the estimate is being overridden or merely coincides.
    pinned = 0.25
    inst.config_manager.user_params["mulensinstrument.0.f_blend"] = {
        "initval": pinned
    }

    # Act
    f_total, q_source, _q_flux = inst._estimate_flux_components(
        t, flux, xyz, 0.0, 0.0, 0, inst.geometry
    )

    # Assert
    assert f_total * q_source == pytest.approx(f_total - pinned, rel=1e-9)
    assert f_total - f_total * q_source == pytest.approx(pinned, rel=1e-9)


def test_multisource_bootstrap_without_a_user_f_blend_is_unchanged():
    """
    Given the same two-source light curve and NO f_blend entry,
    When the flux bootstrap runs,
    Then it recovers the truth via the full NNLS -- the pre-existing path is
      untouched by the fix above.
    """
    # Arrange
    f_blend, f_src = 0.4, (0.6, 0.2)
    inst, t, flux, xyz = _make_2s_inst(f_blend=f_blend, f_src=f_src)

    # Act
    f_total, q_source, _q_flux = inst._estimate_flux_components(
        t, flux, xyz, 0.0, 0.0, 0, inst.geometry
    )

    # Assert
    assert f_total == pytest.approx(sum(f_src) + f_blend, rel=1e-6)
    assert f_total * q_source == pytest.approx(sum(f_src), rel=1e-6)


def test_nonpositive_user_f_total_falls_back_with_a_warning(caplog):
    """
    Given f_source and f_blend entries whose SUM is not positive,
    When the flux bootstrap runs,
    Then it falls back to the data's own baseline and warns naming both
      entries -- the both-user branch used to return the sum unchecked, so
      log_f_total took log10 of a non-positive number (surfacing much later as
      a missing-start error naming the wrong parameter) and
      _scale_flux_amplitudes derived negative upper bounds from it
      (review 2.6.3).
    """
    # Arrange -- a negative BLEND is legitimate (difference imaging); it is
    # the negative TOTAL that is not.
    inst, t, flux, xyz = _make_inst_with_q_source_data(f_baseline=0.62)
    inst.config_manager.user_params["mulensinstrument.0.f_source"] = {
        "initval": 0.5
    }
    inst.config_manager.user_params["mulensinstrument.0.f_blend"] = {
        "initval": -0.5
    }

    # Act
    with caplog.at_level("WARNING"):
        f_total, q_source, _q_flux = inst._estimate_flux_components(
            t, flux, xyz, 0.0, 0.0, 0, inst.geometry
        )

    # Assert
    assert f_total > 0.0
    assert 0.0 < q_source <= 1.0
    assert "f_source" in caplog.text and "f_blend" in caplog.text


def test_positive_user_f_total_is_still_taken_verbatim():
    """
    Given f_source and f_blend entries summing to a positive baseline,
    When the flux bootstrap runs,
    Then the user's numbers are used exactly -- the guard above must not
      disturb the ordinary both-user path.
    """
    # Arrange
    inst, t, flux, xyz = _make_inst_with_q_source_data()
    inst.config_manager.user_params["mulensinstrument.0.f_source"] = {
        "initval": 0.5
    }
    inst.config_manager.user_params["mulensinstrument.0.f_blend"] = {
        "initval": 0.1
    }

    # Act
    f_total, q_source, _q_flux = inst._estimate_flux_components(
        t, flux, xyz, 0.0, 0.0, 0, inst.geometry
    )

    # Assert
    assert f_total == pytest.approx(0.6)
    assert q_source == pytest.approx(0.5 / 0.6)


def test_log_f_total_bootstrap_yields_to_user_params():
    """
    Given a MulensInstrument with a data-estimated total flux,
    When register_parameters declares the manifest,
    Then log_f_total is pushed as a PRECEDENCE_DERIVED_DATA hint (so a user value in
      params.yaml wins) and the manifest carries no direct initval override
      (which would bypass provenance ranking and clobber the user's restart
      point from a previous MAP).
    """
    from exozippy.config import PRECEDENCE_DERIVED_DATA

    class _RecordingConfigManager(_DummyConfigManager):
        def __init__(self):
            self.hints = {}

        def add_hint(self, path, value, rank=PRECEDENCE_DERIVED_DATA):
            self.hints[path] = (value, rank)

    # Arrange
    inst = MulensInstrument.__new__(MulensInstrument)
    inst.config = [{"file": "dummy.txt"}]
    inst.n_elements = 1
    inst.names = ["Roman"]
    inst.config_manager = _RecordingConfigManager()
    inst.fs_init = [0.6038]
    inst.q_source_init = [0.65]
    # __init__ is bypassed above, so stand in for the state
    # register_parameters reads from it: the base's GP and robust-likelihood
    # configs (no file sets gp: or likelihood:, so both register nothing) and
    # the detrend column count (no extra data columns here), and the source
    # count load_data sets at stage 1 (review 2.6.7 removed the
    # getattr(..., 1) default that used to stand in for it silently).
    inst._load_gp_config()
    inst._load_likelihood_config()
    inst.total_detrend_cols = 0
    inst._n_sources = 1

    # Act
    inst.register_parameters(_DummySystem())

    # Assert
    assert inst.manifest["log_f_total"] is None, (
        "manifest must not set initval directly — it would override the user's "
        "params.yaml value regardless of provenance rank"
    )
    hint_val, hint_rank = inst.config_manager.hints[
        "mulensinstrument.0.log_f_total"
    ]
    assert hint_val == pytest.approx(np.log10(0.6038))
    assert hint_rank == PRECEDENCE_DERIVED_DATA


# ---------------------------------------------------------------------------
# q derived from masses (regression for ghost-parameter bug)
# ---------------------------------------------------------------------------


def test_q_absent_from_pspl_manifest():
    """
    Given a PSPL lens config with one lens body,
    When register_parameters runs,
    Then 'q' is not in the manifest (no companion, no mass ratio).
    """
    lens = _make_lens(n_star=2)
    system = _bodies_system(n_star=2)
    lens.build_maps()
    lens.register_parameters(system)

    assert "q" not in lens.manifest


def test_q_is_derived_for_planet_companion():
    """
    Given a binary lens with a planet companion,
    When register_parameters runs,
    Then 'q' is in the manifest as a derived parameter (has expr_key) and
      its deps reference 'planet.mass' for the companion.

    Post-split q is a full-length per-BODY vector with element 0 (the
    primary) masked inactive, so a wholly derived parameter's expr_key is
    spelled as the per-element selector {block: mask} rather than the bare
    block name -- mode_manifest keeps the selector precisely because the
    inactive element must NOT be claimed by the expression.  Same claim as
    before: q is derived from the 'default' block on every companion
    element.
    """
    lens = _make_lens(
        n_star=2,
        n_planet=1,
        lens=[{"body": "star.A"}, {"body": "planet.b"}],
        source=[{"body": "star.B"}],
    )
    system = _bodies_system(n_star=2, n_planet=1)
    lens.build_maps()
    lens.register_parameters(system)

    assert "q" in lens.manifest
    q_entry = lens.manifest["q"]
    assert isinstance(q_entry, dict)
    expr_key = q_entry.get("expr_key")
    assert set(expr_key) == {"default"}
    np.testing.assert_array_equal(
        expr_key["default"],
        [False, True],
        err_msg="q must be derived on the companion element, not the primary",
    )
    deps = q_entry.get("deps", [])
    assert any("planet.mass" in d for d in deps), (
        f"planet companion: expected 'planet.mass' dep, got {deps}"
    )
    assert any("star.mass" in d for d in deps), (
        f"planet companion: expected 'star.mass' dep for primary, got {deps}"
    )


def test_q_deps_use_star_mass_for_stellar_binary():
    """
    Given a binary lens with a stellar companion (two stars),
    When register_parameters runs,
    Then 'q' deps reference 'star.mass' for both primary and companion
      (not 'planet.mass').
    """
    lens = _make_lens(
        n_star=3,
        lens=[{"body": "star.A"}, {"body": "star.B"}],
        source=[{"body": "star.C"}],
    )
    system = _bodies_system(n_star=3)
    lens.build_maps()
    lens.register_parameters(system)

    deps = lens.manifest["q"]["deps"]
    assert all("star.mass" in d for d in deps), (
        f"stellar binary: all q deps should reference star.mass, got {deps}"
    )
    assert not any("planet" in d for d in deps), (
        f"stellar binary: no q dep should reference planet, got {deps}"
    )


def test_companion_mass_map_points_to_correct_index():
    """
    Given a binary lens where the companion is planet.0,
    When build_maps runs,
    Then primary_lens_map points to star index 0 and
      companion0_mass_map points to planet index 0.

    The event-level mass maps (mlens_total's typed per-companion deps) are
    MulensEvent's post-split, and stay length 1 -- the natural shape of a
    one-instance component.  Lens has its OWN full-length
    primary_lens_map/companion_body_map for the per-body q; both are
    exercised by the q tests above.
    """
    event = _make_event(
        n_star=2,
        n_planet=1,
        lens=[{"body": "star.A"}, {"body": "planet.b"}],
        source=[{"body": "star.B"}],
    )
    event.build_maps()

    np.testing.assert_array_equal(event.primary_lens_map, [0])
    np.testing.assert_array_equal(event.companion0_mass_map, [0])


def test_companion_mass_map_stellar_binary_points_to_second_star():
    """
    Given a stellar binary (star.0 primary, star.1 companion),
    When build_maps runs,
    Then companion0_mass_map points to star index 1.
    """
    event = _make_event(
        n_star=3,
        lens=[{"body": "star.A"}, {"body": "star.B"}],
        source=[{"body": "star.C"}],
    )
    event.build_maps()

    np.testing.assert_array_equal(event.primary_lens_map, [0])
    np.testing.assert_array_equal(event.companion0_mass_map, [1])


def test_calc_q_returns_mass_ratio():
    """
    Given companion mass 0.001 and lens mass 0.5 (solar masses),
    When calc_q is called,
    Then the result is 0.001 / 0.5 = 0.002.
    """
    import pytensor
    import pytensor.tensor as pt

    from exozippy.components.mulensing.physics import calc_q

    m_companion = pt.as_tensor_variable(np.array([0.001]))
    m_lens = pt.as_tensor_variable(np.array([0.5]))
    result = float(pytensor.function([], calc_q(m_companion, m_lens))()[0])
    assert result == pytest.approx(0.002, rel=1e-6)


# ---------------------------------------------------------------------------
# sampler_requirements() hook
# ---------------------------------------------------------------------------


def test_pspl_lens_has_no_sampler_requirements():
    """
    Given a PSPL lens (single lens body, no finite source, no use_op flag),
    When sampler_requirements is called,
    Then it returns an empty dict — PSPL uses a symbolic PyTensor formula
      that is NUTS-compatible and imposes no sampler constraints.
    """
    assert _make_event(n_star=2).sampler_requirements() == {}


def test_binary_lens_requires_ptde_and_rejects_gradient_samplers():
    """
    Given a binary lens (two lens bodies — uses the MulensModel Op),
    When sampler_requirements is called,
    Then the returned dict marks 'nuts', 'numpyro', and 'blackjax' as
      incompatible and recommends 'ptde_async', because the Op is not
      differentiable and gradient-based samplers produce invalid results.
    """
    event = _make_event(
        n_star=2,
        n_planet=1,
        lens=[{"body": "star.A"}, {"body": "planet.b"}],
        source=[{"body": "star.B"}],
    )

    reqs = event.sampler_requirements()

    assert "incompatible" in reqs
    assert {"nuts", "numpyro", "blackjax"} <= reqs["incompatible"]
    assert reqs.get("recommended") == "ptde"


def test_pspl_finite_source_requires_ptde():
    """
    Given a PSPL lens with finite_source: True (also uses the MulensModel Op),
    When sampler_requirements is called,
    Then gradient-based samplers are marked incompatible and 'ptde' (the
      synchronous loop; review 2.4.9) is recommended.
    """
    event = _make_event(n_star=2, event=[{"finite_source": True}])
    reqs = event.sampler_requirements()
    assert "nuts" in reqs.get("incompatible", set())
    assert reqs.get("recommended") == "ptde"


# ---------------------------------------------------------------------------
# t0_par re-resolution in load_data (2026-08-08 review item 1.11)
# ---------------------------------------------------------------------------


class _T0ParConfigManager(_DummyConfigManager):
    def __init__(self, user_params=None, seed_t0=None):
        self.user_params = user_params or {}
        self._seed_t0 = seed_t0

    def seed_start_value(self, path, seed=0):
        # t_0 is a per-SOURCE parameter post-split.
        return self._seed_t0 if path == "source.0.t_0" else None


def _t0_par_fixture(user_params=None, seed_t0=None, event_config=None):
    inst = MulensInstrument.__new__(MulensInstrument)
    inst.config_manager = _T0ParConfigManager(user_params, seed_t0)
    system = _DummySystem()
    # t0_par is an EVENT option post-split, so the resolver reads the
    # mulensevent block.  _DummySystem is the shared conftest's empty
    # namespace, so the stub is attached here.
    system.mulensevent = _DummySystem()
    system.mulensevent.config = [event_config or {}]
    return inst, system


def test_t0_par_explicit_config_wins():
    """
    Given an explicit mulensevent t0_par alongside a user t_0 and a seed,
    When the final t0_par is resolved in load_data,
    Then the explicit config value wins.
    """
    inst, system = _t0_par_fixture(
        user_params={"source.0.t_0": {"initval": 2458800.0}},
        seed_t0=2458700.0,
        event_config={"t0_par": 2458554.89},
    )
    times = np.linspace(2458500.0, 2458600.0, 11)
    assert inst._resolve_t0_par_final(system, times) == 2458554.89


def test_t0_par_user_t0_beats_seed():
    """
    Given both a user source.0.t_0 initval and a seed,
    When the final t0_par is resolved,
    Then the user's value wins (seeds sit below PRECEDENCE_USER).
    """
    inst, system = _t0_par_fixture(
        user_params={"source.0.t_0": {"initval": 2458800.0}},
        seed_t0=2458700.0,
    )
    times = np.linspace(2458500.0, 2458600.0, 11)
    assert inst._resolve_t0_par_final(system, times) == 2458800.0


def test_t0_par_uses_the_seed():
    """
    Given no explicit t0_par and no user t_0 (the peak-finder workflow:
      the params file omits the microlensing start values),
    When the final t0_par is resolved after the seeds arrived,
    Then the seed t_0 is used -- NOT the 2450000.0 construction-time default
      that parked the Skowron reference epoch ~8300 days before the data
      (2026-08-08 review item 1.11).
    """
    inst, system = _t0_par_fixture(seed_t0=2458554.89)
    times = np.linspace(2458500.0, 2458600.0, 11)
    assert inst._resolve_t0_par_final(system, times) == 2458554.89


def test_t0_par_falls_back_to_median_data_time():
    """
    Given no explicit t0_par, no user t_0, and no seeds,
    When the final t0_par is resolved,
    Then the median data time anchors the frame (keeps the linear Earth
      extrapolation within the season) instead of a fixed ancient epoch.
    """
    inst, system = _t0_par_fixture()
    times = np.linspace(2458500.0, 2458600.0, 11)
    assert inst._resolve_t0_par_final(system, times) == pytest.approx(
        2458550.0
    )


# ---------------------------------------------------------------------------
# Unknown sampler key warning
# ---------------------------------------------------------------------------


def test_known_sampler_keys_excludes_legacy_step_method():
    """
    Given the set of recognized sampler config keys,
    When checked for the legacy 'step_method' key a student used previously,
    Then 'step_method' is absent (so the unknown-key warning fires) and
      'method' is present (the correct key for choosing the sampler).
    """
    assert "step_method" not in KNOWN_SAMPLER_KEYS
    assert "method" in KNOWN_SAMPLER_KEYS


def test_unknown_sampler_key_is_detected(caplog):
    """
    Given a sampler config dict containing the unrecognized key 'step_method',
    When the set difference against KNOWN_SAMPLER_KEYS is computed
      (replicating the logic in run.py),
    Then 'step_method' appears in the unknown-key list and 'draws' does not.
    """
    sampler_cfg = {"step_method": "PTDE", "draws": 1000, "method": "ptde"}

    unknown = sorted(set(sampler_cfg) - KNOWN_SAMPLER_KEYS)

    assert "step_method" in unknown
    assert "draws" not in unknown
    assert "method" not in unknown


# ---------------------------------------------------------------------------
# _check_data_format / the flux bootstrap read the PROBED geometry
# ---------------------------------------------------------------------------


def _flux_labelled_as_magnitudes(t0=2458554.89, u0=0.14, tE=18.0, n=600):
    """A light curve in normalized FLUX that a user forgot to declare, so it
    is read as 'magnitudes'.  The file's values get LARGER at peak, so
    load_data's mag->flux conversion turns the peak into the FAINTEST part of
    the curve -- exactly what the check exists to catch.

    Returns the post-conversion arrays load_data would hand _check_data_format
    (which now works entirely in flux, like the rest of the component)."""
    t = np.linspace(t0 - 60, t0 + 60, n)
    tau = (t - t0) / tE
    u = np.sqrt(tau**2 + u0**2)
    file_values = (u**2 + 2.0) / (u * np.sqrt(u**2 + 4.0))
    file_err = np.full(n, 0.001)
    # load_data's magnitude branch, applied to values that are really flux.
    flux = 10.0 ** (-0.4 * file_values)
    err = (np.log(10.0) / 2.5) * flux * file_err
    return t, flux, err, np.zeros((n, 3))


def _run_check(geometry, caplog):
    inst = MulensInstrument.__new__(MulensInstrument)
    t, f, e, xyz = _flux_labelled_as_magnitudes()
    with caplog.at_level(logging.WARNING):
        inst._check_data_format(t, f, e, xyz, 0.0, 0.0, "OGLE-I", geometry)
    return caplog.text


_TRAJECTORY = {
    "source.0.t_0": 2458554.89,
    "source.0.u_0": 0.14,
    "mulensevent.0.t_E": 18.0,
}


def test_check_data_format_warns_on_an_informed_trajectory(caplog):
    """
    Given flux data mislabelled as magnitudes and an informed trajectory,
    When _check_data_format runs,
    Then it warns that the data may be in flux units.
    """
    assert "may be in flux units" in _run_check(_geometry(_TRAJECTORY), caplog)


def test_check_data_format_sees_a_seed_only_trajectory(caplog):
    """
    Given flux data mislabelled as magnitudes, and a trajectory known ONLY
      from the seed-0 hints (the automated workflow -- the peak finder --
      where the user typed no start values at all),
    When the geometry is probed through a real ConfigManager and the check
      runs,
    Then it warns.  The check once read cm.user_params alone and returned at
      the very first `t0 is None` in precisely the workflow it was most needed
      in; the probe layers the seed-0 hints exactly as stage 4 does.
    """
    # Arrange
    from exozippy.config import ConfigManager

    config = {
        "star": [{"name": "Lens"}, {"name": "Source"}],
        "mulensevent": [{}],
        "lens": [{"body": "star.Lens"}],
        "source": [{"body": "star.Source"}],
    }
    cm = ConfigManager({}, system_config=config)
    cm.add_seed_hints([dict(_TRAJECTORY)], source="test")
    inst = MulensInstrument.__new__(MulensInstrument)
    inst.config_manager = cm
    inst._n_sources = 1
    system = _DummySystem()
    system.lens = _DummyComponent(1)
    system.lens.n_companions = 0

    # Act
    geometry = inst._probe_bootstrap_geometry(system)

    # Assert
    assert geometry("mulensevent.0.t_E") == pytest.approx(18.0)
    assert "may be in flux units" in _run_check(geometry, caplog)


def test_check_data_format_silent_without_any_trajectory(caplog):
    """
    Given no informed trajectory at all,
    When _check_data_format runs,
    Then it returns silently (no trajectory, nothing to compare).
    """
    assert _run_check(_geometry({}), caplog) == ""


def test_an_underivable_t_E_skips_rather_than_inventing_30_days(caplog):
    """
    Given t_0 and u_0 but NO derivable t_E,
    When the flux-direction check and the flux bootstrap run,
    Then the check is skipped and the bootstrap takes its no-geometry branch,
      naming t_E -- review 2.6.30(b): both used to substitute an invented
      30 d, so they described a different event.
    """
    # Arrange
    no_te = {k: v for k, v in _TRAJECTORY.items() if k != "mulensevent.0.t_E"}
    inst, t, flux, xyz = _make_inst_with_q_source_data()
    inst.geometry = _geometry(no_te)

    # Act
    text = _run_check(_geometry(no_te), caplog)
    with caplog.at_level(logging.DEBUG, logger="exozippy"):
        f_total, q_source, _q_flux = inst._estimate_flux_components(
            t, flux, xyz, 0.0, 0.0, 0, inst.geometry
        )

    # Assert
    assert text == ""
    assert q_source == inst._q_source_declared(0)[0]
    assert f_total == pytest.approx(
        MulensInstrument._baseline_flux_fallback(flux)
    )
    assert "t_E has no start derivable" in caplog.text


@pytest.mark.parametrize("tE", [None, 0.0, -18.0])
def test_the_pspl_column_refuses_a_missing_or_nonpositive_t_E(tE):
    """
    Given no t_E, or a non-positive one,
    When the bootstrap's PSPL column is asked for,
    Then it raises instead of inventing 30 d or abs()-ing the sign away
      (review 2.6.30(b)).
    """
    t = np.linspace(-10.0, 10.0, 5)
    z = np.zeros_like(t)
    with pytest.raises(ValueError, match="t_E"):
        MulensInstrument._pspl_magnification(t, z, z, 0.0, 0.1, tE, 0.0, 0.0)


@pytest.mark.slow
def test_ob170114_bootstrap_sees_the_engine_derived_t_E_and_pi_E(monkeypatch):
    """
    Given examples/ob170114, whose params file derives t_E and pi_E from the
      lens/source masses, distances and proper motions (and names neither),
    When it is prepared,
    Then the flux bootstrap is handed the engine's start -- t_E = 173.0 d,
      pi_E = (0.167, 0.127) -- where it used to see t_E = None and invent
      30 d with no parallax (review 2.6.30(b)).
    """
    # Arrange
    from pathlib import Path

    import yaml

    from exozippy.system import System

    example = Path(__file__).parent.parent / "examples" / "ob170114"
    monkeypatch.chdir(example)
    config = yaml.safe_load((example / "ob170114.yaml").read_text())
    user_params = yaml.safe_load(
        (example / config["parameter_file"]).read_text()
    )
    seen = []
    real = MulensInstrument._estimate_flux_components

    def spy(self, *args):
        seen.append(args[-1])
        return real(self, *args)

    monkeypatch.setattr(MulensInstrument, "_estimate_flux_components", spy)

    # Act
    system = System(config, user_params)
    system.prepare()

    # Assert
    assert seen, "the flux bootstrap never ran"
    geometry = seen[0]
    # The published Mroz+26 values, which the shipped leaf seeds reproduce
    # in the GEOCENTRIC frame the model uses.  Before review 8.6.23 the
    # engine's heliocentric relations handed the bootstrap 123.19 d and
    # (0.110, 0.178) -- not the event the model is built at.
    assert geometry("mulensevent.0.t_E") == pytest.approx(172.9987, rel=1e-3)
    assert geometry("mulensevent.0.pi_E_N") == pytest.approx(0.1670, rel=1e-3)
    assert geometry("mulensevent.0.pi_E_E") == pytest.approx(0.1270, rel=1e-3)
    # ...and it is the start stage 4 settles on, not a stage-1 artifact.
    cm = system.config_manager
    assert cm.resolve("mulensevent", "t_E", element=0)["initval"][
        0
    ] == pytest.approx(geometry("mulensevent.0.t_E"), rel=1e-9)


# ---------------------------------------------------------------------------
# Review 3.4: the Op's line of sight is frozen at build time -- keep the
# freeze, but say so when (and only when) ra/dec are actually sampled.
# ---------------------------------------------------------------------------
def _build_ob08092_with_op(sampled_coords):
    """Build the OB08092 example on the MulensModel Op path.

    ``sampled_coords`` gives the microlensing SOURCE star a positive sigma on
    ra/dec, standing in for the mulens + gaia/abs astrometry topology that is
    the only way those coordinates ever get sampled (a microlensing-only
    source star is auto-pinned by Star.register_parameters).
    """
    import os

    import yaml

    from exozippy.system import System

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    exdir = os.path.join(root, "examples", "ob08092")
    if not os.path.exists(os.path.join(exdir, "ob08092.yaml")):
        pytest.skip("ob08092 example not present")
    with open(os.path.join(exdir, "ob08092.yaml")) as fh:
        cfg = yaml.safe_load(fh)
    with open(os.path.join(exdir, "ob08092.params.yaml")) as fh:
        user_params = yaml.safe_load(fh)

    # use_op is an EVENT option post-split; the Op path is what bakes the
    # coords.
    cfg["mulensevent"][0]["use_op"] = True
    if sampled_coords:
        user_params["star.Source.ra"] = {
            "initval": 266.872583333,
            "sigma": 0.5,
        }
        user_params["star.Source.dec"] = {
            "initval": -34.7265555556,
            "sigma": 0.5,
        }

    cwd = os.getcwd()
    try:
        os.chdir(exdir)  # config data paths are relative
        system = System(cfg, user_params)
        system.prepare()
        system.build_model()
    finally:
        os.chdir(cwd)
    return system


def test_op_coords_warn_when_ra_dec_are_sampled(caplog):
    """
    Given: a microlensing topology whose SOURCE star has sampled ra/dec
    When: the model is built on the MulensModel Op path
    Then: both the event and the galactic model warn that the line of sight
          is frozen, quoting the frozen coordinates

    The freeze itself is correct and deliberate (the parallax projection moves
    ~1e-5 per arcsec of coordinate error); what was missing was saying so.
    The warning is the event's post-split, so its prefix is
    "[mulensevent]".
    """
    # Arrange / Act
    with caplog.at_level(logging.WARNING):
        system = _build_ob08092_with_op(sampled_coords=True)
    text = caplog.text

    # Assert
    assert "[mulensevent]" in text and "FROZEN at the start value" in text
    assert "[galacticmodel]" in text and "FROZEN at the start value" in text
    assert "266.872583" in text  # the START value, not a prior draw
    # and the configuration under test really does sample them
    source_ndx = int(system.mulensevent.source_map[0])
    assert bool(np.atleast_1d(system.star.ra.is_sampled)[source_ndx])


def test_op_coords_do_not_warn_when_ra_dec_are_pinned(caplog):
    """
    Given: an ordinary microlensing fit, whose ra/dec are pinned
    When: the model is built on the MulensModel Op path
    Then: nothing is said -- a warning on every microlensing fit is a warning
          nobody reads
    """
    # Arrange / Act
    with caplog.at_level(logging.WARNING):
        system = _build_ob08092_with_op(sampled_coords=False)
    text = caplog.text

    # Assert
    source_ndx = int(system.mulensevent.source_map[0])
    assert not np.atleast_1d(system.star.ra.is_sampled)[source_ndx]
    assert not np.atleast_1d(system.star.dec.is_sampled)[source_ndx]
    assert "FROZEN at the start value" not in text


def test_op_coords_are_the_start_value_not_a_prior_draw():
    """
    Given: a microlensing topology with SAMPLED source ra/dec
    When: the coordinates baked into the Op are read
    Then: they are the resolved START value

    The old code read ``float(star.ra.value[i].eval())``.  A sampled element's
    value node is a random variable, so ``.eval()`` draws from its prior: the
    coordinates were not frozen at the start value at all, they were frozen at
    an arbitrary draw (measured 0.36 deg away for this configuration).
    """
    # Arrange
    system = _build_ob08092_with_op(sampled_coords=True)
    source_ndx = int(system.mulensevent.source_map[0])

    # Act
    ra_deg, dec_deg = system.mulensevent._frozen_op_coords_deg(
        system, source_ndx
    )
    # Seeded, and several draws: one unseeded draw from the 0.5 deg prior
    # landed within 1e-3 deg of the start about once in 600 runs (CI flake).
    drawn_deg = (
        pm.draw(system.star.ra.value[source_ndx], draws=20, random_seed=0)
        * 180.0
        / np.pi
    )

    # Assert
    assert ra_deg == pytest.approx(266.872583333, abs=1e-6)
    assert dec_deg == pytest.approx(-34.7265555556, abs=1e-6)
    # and the draws really are somewhere else, so this is not a vacuous test
    assert np.max(np.abs(drawn_deg - ra_deg)) > 1e-3
