# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Unit and memory-safety tests for SolverSteel CUDA VMM buffers (Stage 1: MF 6-vector arrays)."""

from __future__ import annotations

import unittest
import warnings

import numpy as np
import warp as wp

import newton
from newton._src.solvers.steel.vmm import CudaVmmBuffer, CudaVmmBufferGroup, is_vmm_supported
from newton.solvers import SolverSteel


def _stacked_boxes_model(worlds: int, boxes_per_world: int, device: str, *, vel_limit: float | None = None):
    tpl = newton.ModelBuilder()
    for k in range(boxes_per_world):
        b = tpl.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.1 + k * 0.2), wp.quat_identity()))
        tpl.add_shape_box(b, hx=0.1, hy=0.1, hz=0.1)
    builder = newton.ModelBuilder()
    builder.replicate(tpl, worlds, spacing=(1.0, 0.0, 0.0))
    builder.add_ground_plane()
    if vel_limit is not None:
        SolverSteel.register_custom_attributes(builder)
    model = builder.finalize(device=device)
    if vel_limit is not None:
        lin = getattr(model, "steel").rigid_body_max_linear_velocity
        lin.fill_(float(vel_limit))
    return model


class TestSteelVmm(unittest.TestCase):
    def _require_cuda_vmm(self):
        if not wp.is_cuda_available():
            self.skipTest("CUDA unavailable")
        dev = wp.get_device("cuda:0")
        if not is_vmm_supported(dev):
            self.skipTest("CUDA VMM unsupported on cuda:0")
        return dev

    def test_vmm_buffer_group_reserve_grow_and_rollback(self):
        dev = self._require_cuda_vmm()
        vbytes = 16 * 1024 * 1024
        bufs = [CudaVmmBuffer(vbytes, dev, init_byte=0) for _ in range(4)]
        group = CudaVmmBufferGroup(dev, [(b, 24) for b in bufs])
        try:
            self.assertEqual(group.resident_bytes, 0)
            self.assertEqual(group.virtual_bytes, 4 * vbytes)
            delta1 = group.ensure_mapped_elements(1024 * 16)
            self.assertGreater(delta1, 0)
            res_after_1 = group.resident_bytes
            # Inject failure on 4th buffer after buffers 0..2 have mapped & queued memset.
            with self.assertRaisesRegex(RuntimeError, "Injected VMM failure"):
                group.ensure_mapped_elements(1024 * 256, _fail_on_index=3)
            # Rollback must leave resident_bytes unchanged!
            self.assertEqual(group.resident_bytes, res_after_1)
            # Subsequent valid grow still works cleanly.
            delta2 = group.ensure_mapped_elements(1024 * 256)
            self.assertGreater(delta2, 0)
        finally:
            group.close()

    def test_vmm_ordered_bitwise_parity_forced_growth(self):
        self._require_cuda_vmm()
        worlds = 512  # 512 * 512 * 24 = 6 MiB >= 4 MiB threshold
        model = _stacked_boxes_model(worlds, 4, "cuda:0")
        pipe = newton.CollisionPipeline(model, include_static_kinematic_pairs=False)
        contacts = pipe.contacts()

        dense = SolverSteel(
            model,
            free_body_constraint_max=512,
            deterministic=wp.DeterministicMode.RUN_TO_RUN,
            warn_constraint_overflow=False,
        )
        vmm = SolverSteel(
            model,
            free_body_constraint_max=512,
            deterministic=wp.DeterministicMode.RUN_TO_RUN,
            warn_constraint_overflow=False,
            virtual_memory_buffers=True,
            virtual_memory_growth="sync",
            virtual_memory_initial_rows=16,
            virtual_memory_row_block=16,
        )
        try:
            st0 = vmm.virtual_memory_stats()
            self.assertTrue(st0["enabled"])
            self.assertEqual(st0["mapped_mf_rows"], 16)
            self.assertLess(st0["resident_bytes"], st0["virtual_bytes"])

            s_d0, s_d1 = model.state(), model.state()
            s_v0, s_v1 = model.state(), model.state()
            ctrl = model.control()
            for _ in range(6):
                s_d0.clear_forces()
                s_v0.clear_forces()
                pipe.collide(s_d0, contacts)
                dense.step(s_d0, s_d1, ctrl, contacts, 1.0 / 240.0)
                # Pass the exact same contact stream to VMM; if bitwise identical, s_v0 == s_d0 every step.
                vmm.step(s_v0, s_v1, ctrl, contacts, 1.0 / 240.0)
                s_d0, s_d1 = s_d1, s_d0
                s_v0, s_v1 = s_v1, s_v0
            wp.synchronize()

            st1 = vmm.virtual_memory_stats()
            self.assertGreater(st1["mapped_mf_rows"], 16)
            self.assertLess(st1["mapped_mf_rows"], 512)
            self.assertFalse(st1["sticky_overflow_mf"])
            np.testing.assert_array_equal(s_v0.body_q.numpy(), s_d0.body_q.numpy())
            np.testing.assert_array_equal(s_v0.body_qd.numpy(), s_d0.body_qd.numpy())
        finally:
            vmm.close()

    def test_vmm_in_place_mass_interval2_sleeping_patches(self):
        self._require_cuda_vmm()
        worlds = 512
        model = _stacked_boxes_model(worlds, 4, "cuda:0")
        pipe = newton.CollisionPipeline(model, include_static_kinematic_pairs=False)
        contacts = pipe.contacts()
        common = dict(
            free_body_constraint_max=512,
            deterministic=wp.DeterministicMode.RUN_TO_RUN,
            update_mass_matrix_interval=2,
            friction_anchor_beta=0.2,
            warn_constraint_overflow=False,
        )
        dense = SolverSteel(model, **common)
        vmm = SolverSteel(
            model,
            **common,
            virtual_memory_buffers=True,
            virtual_memory_growth="sync",
            virtual_memory_initial_rows=16,
            virtual_memory_row_block=16,
        )
        try:
            sd = model.state()
            sv = model.state()
            ctrl = model.control()
            for _ in range(5):
                sd.clear_forces()
                sv.clear_forces()
                pipe.collide(sd, contacts)
                dense.step(sd, sd, ctrl, contacts, 1.0 / 240.0)
                vmm.step(sv, sv, ctrl, contacts, 1.0 / 240.0)
            wp.synchronize()
            self.assertGreater(vmm.virtual_memory_stats()["mapped_mf_rows"], 16)
            np.testing.assert_array_equal(sv.body_q.numpy(), sd.body_q.numpy())
            np.testing.assert_array_equal(sv.body_qd.numpy(), sd.body_qd.numpy())
        finally:
            vmm.close()

    def test_vmm_next_step_sticky_overflow_and_velocity_only_loss(self):
        self._require_cuda_vmm()
        worlds = 512
        # 1) Contact overflow under next_step: initial=16, demand ~54 -> truncates safely, sticky_overflow persists across grow!
        model = _stacked_boxes_model(worlds, 4, "cuda:0")
        pipe = newton.CollisionPipeline(model, include_static_kinematic_pairs=False)
        contacts = pipe.contacts()
        vmm = SolverSteel(
            model,
            free_body_constraint_max=512,
            deterministic=wp.DeterministicMode.RUN_TO_RUN,
            warn_constraint_overflow=False,
            virtual_memory_buffers=True,
            virtual_memory_growth="next_step",
            virtual_memory_initial_rows=16,
            virtual_memory_row_block=16,
        )
        try:
            s0, s1, ctrl = model.state(), model.state(), model.control()
            pipe.collide(s0, contacts)
            vmm.step(s0, s1, ctrl, contacts, 1.0 / 240.0)
            wp.synchronize()
            st = vmm.virtual_memory_stats()
            self.assertEqual(st["mapped_mf_rows"], 16)
            self.assertTrue(st["sticky_overflow_mf"])
            self.assertGreater(st["sticky_demand_mf"], 16)
            # Growing must NOT erase sticky_overflow_mf!
            self.assertTrue(vmm.grow_virtual_memory())
            st2 = vmm.virtual_memory_stats()
            self.assertGreater(st2["mapped_mf_rows"], 16)
            self.assertTrue(st2["sticky_overflow_mf"])
            self.assertTrue(vmm.acknowledge_virtual_memory_overflow())
            self.assertFalse(vmm.virtual_memory_stats()["sticky_overflow_mf"])
        finally:
            vmm.close()

        # 2) Velocity-only truncation: 1 box/world (~8 contact rows) + 12 velocity-limit rows > mapped=12!
        model_vl = _stacked_boxes_model(worlds, 1, "cuda:0", vel_limit=0.5)
        pipe_vl = newton.CollisionPipeline(model_vl, include_static_kinematic_pairs=False)
        contacts_vl = pipe_vl.contacts()
        vmm_vl = SolverSteel(
            model_vl,
            free_body_constraint_max=512,
            warn_constraint_overflow=False,
            virtual_memory_buffers=True,
            virtual_memory_growth="next_step",
            virtual_memory_initial_rows=12,
            virtual_memory_row_block=16,
        )
        try:
            s0, s1, ctrl = model_vl.state(), model_vl.state(), model_vl.control()
            pipe_vl.collide(s0, contacts_vl)
            vmm_vl.step(s0, s1, ctrl, contacts_vl, 1.0 / 240.0)
            wp.synchronize()
            st_vl = vmm_vl.virtual_memory_stats()
            self.assertTrue(st_vl["sticky_overflow_mf"])
            self.assertGreater(st_vl["sticky_demand_mf"], 12)
        finally:
            vmm_vl.close()

    def test_vmm_capture_rejects_partial_and_allows_full_backed(self):
        self._require_cuda_vmm()
        worlds = 512
        model = _stacked_boxes_model(worlds, 1, "cuda:0")
        pipe = newton.CollisionPipeline(model, include_static_kinematic_pairs=False)
        contacts = pipe.contacts()
        vmm = SolverSteel(
            model,
            free_body_constraint_max=512,
            warn_constraint_overflow=False,
            virtual_memory_buffers=True,
            virtual_memory_initial_rows=16,
        )
        try:
            s0, s1, ctrl = model.state(), model.state(), model.control()
            pipe.collide(s0, contacts)
            with self.assertRaisesRegex(RuntimeError, "ensure_virtual_memory_rows"):
                with wp.ScopedCapture(device="cuda:0"):
                    vmm.step(s0, s1, ctrl, contacts, 1.0 / 240.0)
            vmm.ensure_virtual_memory_rows(full=True)
            self.assertEqual(vmm.virtual_memory_stats()["mapped_mf_rows"], 512)
            with wp.ScopedCapture(device="cuda:0") as cap:
                vmm.step(s0, s1, ctrl, contacts, 1.0 / 240.0)
            wp.capture_launch(cap.graph)
            wp.synchronize()
            self.assertTrue(np.isfinite(s1.body_q.numpy()).all())
        finally:
            vmm.close()

    def test_vmm_two_solvers_different_W_and_layout_and_fallbacks(self):
        self._require_cuda_vmm()
        m1 = _stacked_boxes_model(512, 1, "cuda:0")
        m2 = _stacked_boxes_model(1024, 1, "cuda:0")
        s_dense = SolverSteel(m1, free_body_constraint_max=512, warn_constraint_overflow=False)
        s_vmm = SolverSteel(
            m2, free_body_constraint_max=512, warn_constraint_overflow=False, virtual_memory_buffers=True, virtual_memory_initial_rows=16
        )
        try:
            self.assertNotEqual(s_dense._pgs_solve_mf_gs_kernel.key, s_vmm._pgs_solve_mf_gs_kernel.key)
            self.assertTrue(s_vmm._pgs_solve_mf_gs_kernel.key.endswith("_mfrm"))
            self.assertFalse(s_dense._pgs_solve_mf_gs_kernel.key.endswith("_mfrm"))
        finally:
            s_vmm.close()

        # Small scene (< 4 MiB) falls back cleanly with warning
        m_small = _stacked_boxes_model(2, 1, "cuda:0")
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            s_small = SolverSteel(m_small, free_body_constraint_max=512, virtual_memory_buffers=True)
            self.assertFalse(s_small.virtual_memory_stats()["enabled"])
            self.assertTrue(any("falling back to dense" in str(x.message) for x in w))


if __name__ == "__main__":
    unittest.main()
