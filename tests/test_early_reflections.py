"""Early reflections must add STRUCTURE the diffuse tail cannot.

The diffuse model was written on the premise that isotropy is enough to stress a
direction estimator. It is not: an isotropic tail can only blur a peak, never
create a competing one, and a tracker that holds still when the peak jumps is
never asked the hard question. These tests pin the property that makes the
image-source field different in kind -- a second, coherent, correctly-placed peak
that MOVES with the source -- because that property, not the DRR, is the reason
this model exists.
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from spatial.conventions import angular_error_deg, sh_matrix, unit_vector  # noqa: E402
from spatial.doa import grid_642  # noqa: E402
from spatial.reverb import early_reflections, image_sources  # noqa: E402

SR = 16000
ROOM = (12.0, 10.0, 4.0)
REC = (6.0, 5.0, 1.7)


def _steered_power(x, order, n_dir=642):
    """Total steered power per grid direction over the whole signal."""
    gaz, gel = grid_642(n_dir)
    y = sh_matrix(np.radians(gaz), np.radians(gel), order)
    w = y / np.linalg.norm(y, axis=1, keepdims=True)
    return gaz, gel, ((x @ w.T) ** 2).sum(0)


def _static_traj(n_ctrl, az, el, dist, dur):
    t = np.linspace(0.0, dur, n_ctrl)
    return (t, np.full(n_ctrl, az), np.full(n_ctrl, el), np.full(n_ctrl, dist))


def test_direct_path_is_the_zeroth_image():
    """Order 0 must return the source itself, or the geometry is wrong."""
    src = np.array([[7.0, 5.0, 1.7]])
    rel, refl = image_sources(ROOM, REC, src, 0)
    assert rel.shape == (1, 1, 3)
    assert refl.tolist() == [0]
    assert np.allclose(rel[0, 0], np.array([1.0, 0.0, 0.0]))


def test_first_order_gives_six_walls():
    src = np.array([[7.0, 5.0, 1.7]])
    _, refl = image_sources(ROOM, REC, src, 1)
    assert sorted(refl.tolist()) == [0, 1, 1, 1, 1, 1, 1]


def test_reflections_arrive_from_predicted_directions():
    """Every image's peak must land where the mirror geometry says it does."""
    dur, n_ctrl, order = 1.0, 51, 3
    n = int(dur * SR) + 1
    rng = np.random.default_rng(0)
    dry = rng.standard_normal(n)
    az, el, dist = 40.0, 10.0, 3.0
    t, azs, els, dists = _static_traj(n_ctrl, az, el, dist, dur)

    y = early_reflections(dry, azs, els, dists, t, SR, order, ROOM, REC,
                          absorption=0.1, max_order=1)
    gaz, gel, p = _steered_power(y, order)

    src = np.asarray(REC) + unit_vector(az, el) * dist
    rel, refl = image_sources(ROOM, REC, src[None, :], 1)
    rel, refl = rel[0][refl > 0], refl[refl > 0]
    d = np.linalg.norm(rel, axis=-1)
    img_az = np.degrees(np.arctan2(rel[:, 1], rel[:, 0]))
    img_el = np.degrees(np.arcsin(rel[:, 2] / d))

    peak = int(np.argmax(p))
    err = angular_error_deg(gaz[peak], gel[peak], img_az, img_el)
    assert float(np.min(err)) < 20.0, (
        f"strongest reflection peak at ({gaz[peak]:.0f},{gel[peak]:.0f}) matches "
        f"no image direction; closest is {float(np.min(err)):.0f} deg away")


def test_early_field_is_directional_where_a_diffuse_tail_is_not():
    """The whole point: coherent images concentrate power, isotropy does not."""
    from spatial.reverb import diffuse_tail
    dur, n_ctrl, order = 1.0, 51, 3
    n = int(dur * SR) + 1
    dry = np.random.default_rng(1).standard_normal(n)
    t, azs, els, dists = _static_traj(n_ctrl, -70.0, -5.0, 3.0, dur)

    early = early_reflections(dry, azs, els, dists, t, SR, order, ROOM, REC,
                              absorption=0.2, max_order=1)
    tail = diffuse_tail(dry, SR, order, 0.6, np.random.default_rng(2))

    def contrast(x):
        _, _, p = _steered_power(x, order)
        return float(np.max(p) / np.mean(p))

    assert contrast(early) > 2.0 * contrast(tail), (
        f"early field contrast {contrast(early):.2f} is not clearly above the "
        f"diffuse tail's {contrast(tail):.2f}; then it adds no structure")


def test_images_move_with_the_source():
    """A moving source must drag its images, or they are just static clutter."""
    dur, n_ctrl, order = 2.0, 101, 3
    n = int(dur * SR) + 1
    dry = np.random.default_rng(3).standard_normal(n)
    t = np.linspace(0.0, dur, n_ctrl)
    dists = np.full(n_ctrl, 3.0)

    # Compare the image field's own peak between the two halves of the scene.
    # Comparing waveform energy between halves would measure the dry signal's
    # variation, not the motion -- that version of this test failed for exactly
    # that reason and was measuring nothing.
    still = early_reflections(dry, np.full(n_ctrl, 0.0), np.zeros(n_ctrl), dists,
                              t, SR, order, ROOM, REC, absorption=0.2, max_order=1)
    moving = early_reflections(dry, np.linspace(0.0, 90.0, n_ctrl),
                               np.zeros(n_ctrl), dists, t, SR, order, ROOM, REC,
                               absorption=0.2, max_order=1)
    half = len(dry) // 2

    gaz, gel, sa = _steered_power(still[:half], order)
    _, _, sb = _steered_power(still[half:2 * half], order)
    still_moved = angular_error_deg(gaz[int(np.argmax(sa))], gel[int(np.argmax(sa))],
                                    gaz[int(np.argmax(sb))], gel[int(np.argmax(sb))])
    assert float(still_moved) < 10.0, "a still source's images should not wander"

    gaz, gel, p_a = _steered_power(moving[:half], order)
    _, _, p_b = _steered_power(moving[half:2 * half], order)
    moved = angular_error_deg(gaz[int(np.argmax(p_a))], gel[int(np.argmax(p_a))],
                              gaz[int(np.argmax(p_b))], gel[int(np.argmax(p_b))])
    assert float(moved) > 10.0, "the image field's peak did not move with the source"


def test_deterministic():
    """No rng: the same geometry must give bit-identical output."""
    dur, n_ctrl, order = 0.5, 26, 2
    n = int(dur * SR) + 1
    dry = np.random.default_rng(4).standard_normal(n)
    t, azs, els, dists = _static_traj(n_ctrl, 15.0, 0.0, 4.0, dur)
    a = early_reflections(dry, azs, els, dists, t, SR, order, ROOM, REC)
    b = early_reflections(dry, azs, els, dists, t, SR, order, ROOM, REC)
    assert np.array_equal(a, b)
