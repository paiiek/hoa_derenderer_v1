"""The constant-alpha control for the soft linker (kernel="const").

The shipped linker's weight falls away as the assigned peak moves off the
track; the question this arm answers is whether that fall-off does any work, or
whether ANY partial step beats a hard switch. So the only thing to test is that
the constant kernel really is constant: the step is one half of the way to the
peak whatever the angle, where Cauchy's step shrinks with distance.
"""
import numpy as np

from spatial.tracking import link_frames_soft_kernel, unit_vector


def _step_fraction(offset_deg, kernel):
    """Fraction of the way to the peak that one update travels."""
    az = np.array([[0.0], [offset_deg]])
    el = np.array([[0.0], [0.0]])
    out_az, _ = link_frames_soft_kernel(az, el, gate_deg=20.0, kernel=kernel)
    return float(out_az[1, 0]) / offset_deg


def test_const_kernel_ignores_distance():
    fracs = [_step_fraction(d, "const") for d in (2.0, 20.0, 60.0, 120.0)]
    for f in fracs:
        assert abs(f - 0.5) < 1e-6, fracs


def test_cauchy_step_shrinks_with_distance():
    near = _step_fraction(2.0, "cauchy")
    far = _step_fraction(120.0, "cauchy")
    assert near > 0.9
    assert far < 0.1
    assert far < near


def test_const_matches_cauchy_at_the_gate():
    # alpha(c) = 1/2 is why 0.5 is the matched constant, not a tuned one.
    assert abs(_step_fraction(20.0, "const") - _step_fraction(20.0, "cauchy")) < 1e-6


def test_unit_vector_available():
    assert np.allclose(np.linalg.norm(unit_vector(10.0, 5.0)), 1.0)
