# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Synthetic response providers for generalized velocities."""

import unittest

import numpy as np
import warp as wp

import newton
from newton.solvers import SolverSteel


class _Impulse:
    def __init__(self, model):
        impulse = np.zeros(model.joint_dof_count, dtype=np.float32)
        impulse[0] = 0.25
        self.velocity = wp.array(impulse, device=model.device)
        self.result = wp.empty_like(self.velocity)
        self.calls = []

    def prepare(self, solver, state, augmented, control, contacts, dt):
        self.calls.append("prepare")
        wp.copy(solver._v_hat, self.velocity)

    def finish(self, solver, state, augmented, control, contacts, dt):
        self.calls.append("finish")
        wp.copy(self.result, solver._v_out)


class TestResponseProvider(unittest.TestCase):
    def test_free_and_slider(self):
        for slider in (False, True):
            with self.subTest(slider=slider):
                builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
                if slider:
                    body = builder.add_link()
                    joint = builder.add_joint_prismatic(parent=-1, child=body, axis=newton.Axis.X)
                    builder.add_articulation([joint])
                else:
                    body = builder.add_body()
                builder.add_shape_sphere(body, radius=0.1)
                model = builder.finalize(device=wp.get_device())
                provider = _Impulse(model)
                solver = SolverSteel(model, response_provider=provider)
                state, out = model.state(), model.state()
                solver.step(state, out, None, None, 0.01)
                self.assertEqual(provider.calls, ["prepare", "finish"])
                np.testing.assert_allclose(provider.result.numpy(), provider.velocity.numpy(), atol=1e-6)
                np.testing.assert_allclose(out.joint_qd.numpy(), provider.result.numpy(), atol=1e-6)
                self.assertAlmostEqual(float(out.joint_q.numpy()[0]), 0.0025, places=6)
                with self.assertRaises(AttributeError):
                    solver.response_provider = None
                solver = SolverSteel(model)
                solver.step(state, out, None, None, 0.01)
                self.assertEqual(len(provider.calls), 2)
                np.testing.assert_allclose(out.joint_qd.numpy(), 0.0, atol=1e-6)
