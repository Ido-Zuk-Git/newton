# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""The sweep statistics seam records each sweep's move of the impulses and leaves the solve unchanged."""

import unittest
import warnings

import numpy as np
import warp as wp

import newton
from newton import NewtonWarning
from newton._src.solvers.steel import sweep_statistics as stats
from newton._src.solvers.steel._testing import kernel_overrides
from newton.solvers import SolverSteel
from newton.tests.steel._fixtures import steel_mode_options
from newton.tests.unittest_utils import add_function_test, get_cuda_test_devices

DT = 1.0 / 240.0


@wp.kernel
def _family_sums(
    row_type: wp.array2d[int],
    diag: wp.array2d[float],
    impulses: wp.array2d[float],
    previous: wp.array2d[float],
    out: wp.array[float],
):
    sums = stats.StatSums()
    sums = stats.stat_rows(0, 0, 1, row_type.shape[1], row_type, diag, True, impulses, previous, sums)
    for i in range(12):
        out[i] = sums[i]


def _box(builder, x, z, half=0.08, tilt=0.05):
    body = builder.add_body(xform=wp.transform(wp.vec3(x, 0.0, z), wp.quat_rpy(tilt, 0.02, 0.1)))
    builder.add_shape_box(body, hx=half, hy=half, hz=half)


def _boxes_model(device, worlds=2, boxes=3):
    """Boxes leaning on each other and the ground: contact and friction rows from the first step."""
    world = newton.ModelBuilder()
    for k in range(boxes):
        _box(world, 0.01 * k, 0.07 + 0.15 * k)
    builder = newton.ModelBuilder()
    builder.add_ground_plane()
    builder.replicate(world, worlds, spacing=(0.0, 3.0, 0.0))
    return builder.finalize(device=device)


def _arm_model(device, worlds=2):
    """A driven arm pressing on a free box next to a free box: dense rows with joints plus free-body rows."""
    world = newton.ModelBuilder()
    joints, parent = [], -1
    for i in range(3):
        link = world.add_link(xform=wp.transform(wp.vec3(0.0, 0.0, 0.92 - 0.3 * i), wp.quat_identity()))
        world.add_shape_capsule(link, radius=0.04, half_height=0.12)
        parent_xform = (
            wp.transform(wp.vec3(0.0, 0.0, 1.07), wp.quat_identity())
            if parent < 0
            else wp.transform(wp.vec3(0.0, 0.0, -0.15), wp.quat_identity())
        )
        joints.append(
            world.add_joint_revolute(
                parent,
                link,
                axis=wp.vec3(0.0, 1.0, 0.0),
                parent_xform=parent_xform,
                child_xform=wp.transform(wp.vec3(0.0, 0.0, 0.15), wp.quat_identity()),
                limit_lower=-0.6,
                limit_upper=0.6,
                target_ke=200.0,
                target_kd=5.0,
                target_q=0.5,
            )
        )
        parent = link
    world.add_articulation(joints)
    _box(world, 0.0, 0.09)
    builder = newton.ModelBuilder()
    builder.add_ground_plane()
    builder.replicate(world, worlds, spacing=(0.0, 3.0, 0.0))
    return builder.finalize(device=device)


def _rollout(model, *, statistics, steps=6, kernel=None, **solver_options):
    """Step a solver and return (solver, body_q history); ``kernel`` adds kernel overrides."""
    overrides = {"sweep_statistics": statistics} if statistics else {}
    overrides.update(kernel or {})
    with warnings.catch_warnings(), kernel_overrides(overrides):
        warnings.filterwarnings("ignore", category=NewtonWarning)
        solver = SolverSteel(
            model,
            enable_joint_limits=True,
            articulation_constraint_max=64,
            free_body_constraint_max=64,
            deterministic=wp.DeterministicMode.RUN_TO_RUN,
            **solver_options,
        )
    pipeline = newton.CollisionPipeline(model, deterministic=wp.DeterministicMode.RUN_TO_RUN)
    contacts = pipeline.contacts()
    state_0, state_1, control = model.state(), model.state(), model.control()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state_0)
    history = []
    for _ in range(steps):
        state_0.clear_forces()
        pipeline.collide(state_0, contacts)
        solver.step(state_0, state_1, control, contacts, DT)
        state_0, state_1 = state_1, state_0
        history.append(state_0.body_q.numpy().copy())
    return solver, np.asarray(history)


class TestSweepStatisticsOptions(unittest.TestCase):
    def test_parse_option(self):
        self.assertIsNone(stats.parse_option(None))
        self.assertIsNone(stats.parse_option(False))
        self.assertEqual(stats.parse_option(True), stats.SweepStatisticsConfig())
        self.assertEqual(stats.parse_option({"capacity": 8}).capacity, 8)
        with self.assertRaises(ValueError):
            stats.parse_option({"capacity": 0})
        with self.assertRaises(ValueError):
            stats.parse_option({"snapshot_rows": -1})
        with self.assertRaisesRegex(ValueError, "unknown"):
            stats.parse_option({"capacty": 8})
        with self.assertRaises(TypeError):
            stats.parse_option("yes")

    def test_off_by_default(self):
        solver = SolverSteel(_boxes_model("cpu"), iterations=4)
        self.assertIsNone(solver._sweep_statistics)

    def test_family_sums(self):
        """Each row adds its squared move per effective mass to its family; rows without mass are skipped."""
        row_type = wp.array(np.array([[0, 2, 2, 7, 0]], np.int32), dtype=int)
        diag = wp.array(np.array([[2.0, 4.0, 4.0, 1.0, 0.0]], np.float32), dtype=float)
        impulses = wp.array(np.array([[1.0, 0.5, -0.5, 2.0, 3.0]], np.float32), dtype=float)
        previous = wp.array(np.array([[0.0, 0.0, 0.5, 1.0, 3.0]], np.float32), dtype=float)
        out = wp.zeros(12, dtype=float)
        wp.launch(_family_sums, dim=1, inputs=[row_type, diag, impulses, previous], outputs=[out])
        mass = np.array([0.5, 0.25, 0.25, 1.0])  # 1 / diag of the first four rows
        move = np.array([1.0, 0.5, -1.0, 1.0])
        lam = np.array([1.0, 0.5, -0.5, 2.0])
        family = np.array([0, 1, 1, 2])
        expected = np.zeros(12)
        for i in range(4):
            expected[family[i]] += move[i] ** 2 / mass[i]
            expected[3 + family[i]] += lam[i] ** 2 / mass[i]
            expected[6 + family[i]] += 1
            expected[9 + family[i]] = max(expected[9 + family[i]], abs(move[i]) / mass[i])
        np.testing.assert_allclose(out.numpy(), expected, rtol=1.0e-6)
        # The impulses become the previous iterate.
        np.testing.assert_array_equal(previous.numpy(), impulses.numpy())


def _check_records(test, solver, *, path, iterations):
    buffers = solver._sweep_statistics
    test.assertIn(path, buffers.paths)
    data = buffers.read_by_name()
    test.assertGreater(int(data["count"].min()), 0)
    count = int(data["count"].max())
    test.assertLessEqual(count, buffers.config.capacity)
    for name in ("S_N", "S_T", "S_O", "U_N", "U_T", "U_O", "L_N", "L_T", "L_O"):
        test.assertTrue(np.isfinite(data[name]).all(), name)
        test.assertGreaterEqual(float(data[name].min()), 0.0, name)
    valid = np.arange(data["path"].shape[1])[None, :] < data["count"][:, None]
    test.assertTrue(np.all(data["path"][valid] == path))
    # Every launch starts with a flagged first sweep, and sweep indices count up from it.
    starts = data["pass_start"] > 0.5
    test.assertTrue(starts[:, 0].all())
    index = data["iteration"]
    for w in range(index.shape[0]):
        n = int(data["count"][w])
        for k in range(1, n):
            if not starts[w, k]:
                test.assertEqual(index[w, k], index[w, k - 1] + 1)
    return data


def _check_first_sweep_from_rest(test, data):
    """A solve that starts from zero impulses moves each row from 0 to its value: the sweep's S equals its L."""
    for fam in "NTO":
        np.testing.assert_allclose(data[f"S_{fam}"][:, 0], data[f"L_{fam}"][:, 0], rtol=1.0e-5, atol=1.0e-12)


class TestSweepStatisticsCPU(unittest.TestCase):
    def _check(self, model, **options):
        solver, with_stats = _rollout(model, statistics=True, nesterov_momentum=False, **options)
        _, without = _rollout(model, statistics=False, nesterov_momentum=False, **options)
        # Recording reads the impulses and writes elsewhere: the trajectory is the same bit for bit.
        np.testing.assert_array_equal(with_stats.view(np.uint32), without.view(np.uint32))
        data = _check_records(self, solver, path=stats.PATH_CPU, iterations=options["iterations"])
        return solver, data

    def test_cpu_twin_records_free_body_rows(self):
        _, data = self._check(_boxes_model("cpu"), iterations=8, solve_mode="serial")
        # Contact rows moved in the first sweep, and the later sweeps move less than the first.
        self.assertGreater(float(data["S_N"][:, 0].max()), 0.0)
        self.assertGreater(float(data["n_N"].max()), 0.0)
        self.assertGreater(float(data["n_T"].max()), 0.0)
        _check_first_sweep_from_rest(self, data)

    def test_cpu_twin_records_dense_rows(self):
        _, data = self._check(
            _arm_model("cpu"), iterations=8, solve_mode="serial", articulated_contact_response="immediate"
        )
        self.assertGreater(float(data["n_N"].max()), 0.0)

    def test_reset_clears_the_cursor(self):
        solver, _ = self._check(_boxes_model("cpu"), iterations=4, solve_mode="serial")
        solver._sweep_statistics.reset()
        self.assertEqual(int(solver._sweep_statistics.cursor.numpy().max()), 0)

    def test_capacity_counts_dropped_sweeps(self):
        model = _boxes_model("cpu")
        solver, _ = _rollout(
            model, statistics={"capacity": 3}, steps=2, iterations=8, solve_mode="serial", nesterov_momentum=False
        )
        data = solver._sweep_statistics.read()
        self.assertEqual(data["records"].shape[1], 3)
        self.assertGreater(int(data["count"].min()), 3)


class TestSweepStatisticsCUDA(unittest.TestCase):
    """The CUDA loops (added below for each CUDA device)."""


def _fused_model(device):
    builder = newton.ModelBuilder()
    for i in range(4):
        for j in range(4):
            body = builder.add_body(xform=wp.transform(wp.vec3(0.12 * i, 0.12 * j, 0.048), wp.quat_identity()))
            builder.add_shape_box(body, hx=0.05, hy=0.05, hz=0.05)
    builder.add_ground_plane()
    return builder.finalize(device=device)


def test_fused_loop_records_without_changing_the_solve(test, device):
    """The one-launch colored loop logs every sweep of every solve and the trajectory is unchanged bit for bit."""
    model = _fused_model(device)
    options = {**steel_mode_options("colored"), "iterations": 8, "propagation_constraint_max": 4096}
    solver, with_stats = _rollout(model, statistics=True, steps=12, **options)
    test.assertTrue(solver._latency_fused)
    _, without = _rollout(model, statistics=False, steps=12, **options)
    np.testing.assert_array_equal(with_stats.view(np.uint32), without.view(np.uint32))
    data = _check_records(test, solver, path=stats.PATH_FUSED, iterations=8)
    # One solve per step: eight sweeps each, and the moves shrink as the sweeps converge.
    test.assertEqual(int(data["count"].min()), 12 * 8)
    test.assertGreater(float(data["S_N"].max()), 0.0)
    first = data["S_N"][:, 0::8].sum()
    last = data["S_N"][:, 7::8].sum()
    test.assertLess(float(last), float(first))
    test.assertGreater(float(data["n_N"].max()), 0.0)
    test.assertGreater(float(data["n_T"].max()), 0.0)


def test_fused_loop_snapshots_match_the_impulses(test, device):
    """With snapshots the last sweep's copy equals the solver's propagation impulses of the step."""
    model = _fused_model(device)
    options = {**steel_mode_options("colored"), "iterations": 6, "propagation_constraint_max": 4096}
    solver, _ = _rollout(model, statistics={"snapshot_rows": 16}, steps=3, **options)
    data = solver._sweep_statistics.read()
    snapshot = data["snapshot"]
    test.assertEqual(snapshot.shape[2], 16)
    count = int(data["count"].min())
    test.assertEqual(count, 3 * 6)
    # The sweeps of a solve converge: its last snapshot is closer to the one before it than the first is to rest.
    last = snapshot[:, count - 1]
    previous = snapshot[:, count - 2]
    first = snapshot[:, count - 6]
    test.assertLess(np.abs(last - previous).max(), np.abs(first).max() + 1.0e-12)


def test_general_sweep_records_without_changing_the_solve(test, device):
    """The general CUDA sweep logs each sweep and the trajectory is unchanged bit for bit."""
    for nesterov in (False, True):
        with test.subTest(nesterov=nesterov):
            model = _arm_model(device)
            options = {
                "iterations": 8,
                "articulated_contact_response": "immediate",
                "nesterov_momentum": nesterov,
                "kernel": {"general_sweep_worlds_per_warp": 1},
            }
            solver, with_stats = _rollout(model, statistics=True, steps=10, **options)
            _, without = _rollout(model, statistics=False, steps=10, **options)
            np.testing.assert_array_equal(with_stats.view(np.uint32), without.view(np.uint32))
            data = _check_records(test, solver, path=stats.PATH_GENERAL, iterations=8)
            test.assertGreater(float(data["S_N"].max()), 0.0)


add_function_test(
    TestSweepStatisticsCUDA,
    "test_fused_loop_records_without_changing_the_solve",
    test_fused_loop_records_without_changing_the_solve,
    devices=get_cuda_test_devices(),
)
add_function_test(
    TestSweepStatisticsCUDA,
    "test_fused_loop_snapshots_match_the_impulses",
    test_fused_loop_snapshots_match_the_impulses,
    devices=get_cuda_test_devices(),
)
add_function_test(
    TestSweepStatisticsCUDA,
    "test_general_sweep_records_without_changing_the_solve",
    test_general_sweep_records_without_changing_the_solve,
    devices=get_cuda_test_devices(),
)


if __name__ == "__main__":
    unittest.main(verbosity=2)
