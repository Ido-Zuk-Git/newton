# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Regular row sweep for the sparse direct closure solve (experimental, ``closure_direct_contacts="sweep"``).

The direct solve factors the loop closures into ``K = H + J_c^T W J_c``. In this mode every other row (contacts,
joint limits, mimic, drive, friction and velocity-limit rows, on any articulation or free body of the world) is built
by Steel's regular row builders into the regular per-world ``J`` / ``Y`` buffers and swept by Steel's regular
matrix-free Gauss-Seidel kernel. Only the mechanism's block of each row's response changes: the solve kernel writes
``Y = K^-1 J^T`` there (and adds ``J Y`` to the diagonal) right after the factor; the other blocks keep their regular
responses (``H^-1 J^T`` of other articulations, the closed-form free-body rows).

Order within a step (see ``SolverSteel._launch_pgs_solve``):

1. Before the rows are built, :func:`launch_clear_rows` zeroes the mechanism rows the previous step wrote (``J`` and,
   when the world buffers alias the mechanism group, ``Y``), so the closure rows' slots are never touched.
2. The regular ``H^-1 J^T`` skips the mechanism group; with several articulations per world :func:`launch_stage_rows`
   copies the mechanism's ``J`` into the world rows and zeroes its ``Y`` block. Diagonals and the contact warm start
   then see only the other sides.
3. The direct solve: closures, then the mechanism responses (``closure_direct_sparse`` / ``closure_direct_dense``,
   ``CMODE`` 2); the factored rows get a zero diagonal.
4. The velocity after the closure solve is kept (``v_closure``); with contact warm start the mechanism side of the
   seeded impulses is applied through the new responses (:func:`launch_warmstart`). This equals applying them through
   ``H^-1`` before the closure solve, as the serial path does: ``K^-1 J^T = H^-1 J^T - K^-1 J_c^T W J_c H^-1 J^T``.
5. The regular sweep, which skips the factored rows.
6. :func:`launch_closure_reaction`: each closure row's impulse gains ``-W J_c (v - v_closure)``, so the impulses
   satisfy ``H (v - v_hat) = J^T lambda`` over all rows, as after the compact sweep.

Row offset (kernel override ``closure_sweep_row_offset=True``, one articulation per world): the factored rows are
each world's leading ``R0`` rows, and the regular J / Y buffers do not store them (:func:`allocate_row_offset_rows`):
world ``w``'s row ``r`` lives at row ``w (M - R0) + r`` of a buffer of ``W (M - R0) + R0`` rows, so its unused
leading rows alias the previous world's last rows. Nothing writes the factored rows and nothing reads them with an
effect (zero diagonal; zero impulse at the regular warm start); :func:`launch_check_row_offset` counts the worlds
whose factored rows are not exactly the leading ``R0`` (status[3]).
"""

from __future__ import annotations

import warp as wp

from .friction_patches import WARP_DETERMINISM_OFF
from .kernels import PGS_CONSTRAINT_TYPE_CONNECT, PGS_CONSTRAINT_TYPE_MIMIC

wp.set_module_options({"enable_backward": False, **WARP_DETERMINISM_OFF})


@wp.kernel
def ds_sweep_clear_rows(
    constraint_count: wp.array[int],
    row_type: wp.array2d[int],
    max_constraints: int,
    size: int,
    clear_y: int,
    mimic_factored: int,
    J: wp.array3d[float],
    Y: wp.array3d[float],
):
    """Zero the mechanism rows (group index = world) the previous step wrote, factored rows excepted."""
    tid = wp.tid()
    world = tid // max_constraints
    r = tid - world * max_constraints
    if r >= wp.min(constraint_count[world], max_constraints):
        return
    t = row_type[world, r]
    if t == PGS_CONSTRAINT_TYPE_CONNECT or (mimic_factored != 0 and t == PGS_CONSTRAINT_TYPE_MIMIC):
        return
    for d in range(size):
        J[world, r, d] = 0.0
        if clear_y != 0:
            Y[world, r, d] = 0.0


@wp.kernel
def ds_sweep_stage_rows(
    constraint_count: wp.array[int],
    row_type: wp.array2d[int],
    max_constraints: int,
    size: int,
    art_off: wp.array[int],
    J_group: wp.array3d[float],
    J_world: wp.array3d[float],
    Y_world: wp.array3d[float],
):
    """Copy the mechanism's rows into the world rows and zero their mechanism response block (several articulations)."""
    tid = wp.tid()
    world = tid // max_constraints
    r = tid - world * max_constraints
    if r >= wp.min(constraint_count[world], max_constraints):
        return
    if row_type[world, r] == PGS_CONSTRAINT_TYPE_CONNECT:
        return
    off = art_off[world]
    for d in range(size):
        J_world[world, r, off + d] = J_group[world, r, d]
        Y_world[world, r, off + d] = 0.0


@wp.kernel
def ds_sweep_warmstart(
    constraint_count: wp.array[int],
    max_constraints: int,
    size: int,
    art_off: wp.array[int],
    dofi: wp.array2d[int],
    Y_world: wp.array3d[float],
    impulses: wp.array2d[float],
    row_type: wp.array2d[int],
    mimic_factored: int,
    v_out: wp.array[float],
):
    """Apply the mechanism side of the seeded impulses through the factor responses (contact warm start)."""
    tid = wp.tid()
    world = tid // size
    d = tid - world * size
    gd = dofi[world, d]
    if gd < 0:
        return
    off = art_off[world]
    count = wp.min(constraint_count[world], max_constraints)
    acc = float(0.0)
    for r in range(count):
        lam = impulses[world, r]
        t = row_type[world, r]
        if t == PGS_CONSTRAINT_TYPE_CONNECT or (mimic_factored != 0 and t == PGS_CONSTRAINT_TYPE_MIMIC):
            continue
        if lam != 0.0:
            acc += Y_world[world, r, off + d] * lam
    v_out[gd] = v_out[gd] + acc


@wp.kernel
def ds_sweep_closure_reaction(
    world_closure_start: wp.array[int],
    connect_slot: wp.array[int],
    geom_closure: wp.array2d[float],
    rows_local: wp.array[int],
    sup_count: wp.array[int],
    sup_dof: wp.array[int],
    closure_J: wp.array2d[float],
    closure_sw: wp.array2d[float],
    dofi: wp.array2d[int],
    v_closure: wp.array[float],
    v_out: wp.array[float],
    KL: int,
    MAXR: int,
    KJ: int,
    CF: int,
    max_constraints: int,
    impulses: wp.array2d[float],
):
    """``lambda_c -= W J_c (v - v_closure)`` per closure row, with the solve's ``sqrt(W) J_c`` and ``sqrt(W)``."""
    tid = wp.tid()
    per_world = KL * MAXR
    world = tid // per_world
    i = tid - world * per_world
    kl = i // MAXR
    r = i - kl * MAXR
    k = world_closure_start[world] + kl
    slot = connect_slot[k]
    if r >= rows_local[kl] or slot < 0:
        return
    if geom_closure[k, CF - 1] == 0.0:
        return
    ns = sup_count[kl]
    dot = float(0.0)
    for a in range(ns):
        d = sup_dof[kl * KJ + a]
        gd = dofi[world, d]
        if gd >= 0:
            dot += closure_J[world, i * KJ + a] * (v_out[gd] - v_closure[gd])
    impulses[world, slot + r] = impulses[world, slot + r] - closure_sw[world, i] * dot


def launch_clear_rows(solver) -> None:
    """Step 1: zero the mechanism rows of the previous step (before any row builder writes)."""
    buf = solver._closure_direct_sparse
    size = buf.size
    aliased = solver._jy_world_aliased
    wp.launch(
        ds_sweep_clear_rows,
        dim=buf.W * buf.M_D,
        inputs=[solver._constraint_count, solver._row_type, buf.M_D, size, int(aliased), int(buf.mimic_factor)],
        outputs=[solver._J_by_size[size], solver._Y_by_size[size] if aliased else solver._J_by_size[size]],
        device=solver.model.device,
    )


def launch_stage_rows(solver) -> None:
    """Step 2 with several articulations per world: the mechanism's J into the world rows, a zero Y block."""
    buf = solver._closure_direct_sparse
    wp.launch(
        ds_sweep_stage_rows,
        dim=buf.W * buf.M_D,
        inputs=[
            solver._constraint_count,
            solver._row_type,
            buf.M_D,
            buf.size,
            buf.art_off,
            solver._J_by_size[buf.size],
        ],
        outputs=[solver._J_world, solver._Y_world],
        device=solver.model.device,
    )


def launch_warmstart(solver) -> None:
    """Step 4: the mechanism side of the warm-start impulses."""
    buf = solver._closure_direct_sparse
    wp.launch(
        ds_sweep_warmstart,
        dim=buf.W * buf.D,
        inputs=[
            solver._constraint_count,
            buf.M_D,
            buf.D,
            buf.art_off,
            buf.dofi,
            solver._Y_world,
            solver._impulses,
            solver._row_type,
            int(buf.mimic_factor),
        ],
        outputs=[solver._v_out],
        device=solver.model.device,
    )


def launch_closure_reaction(solver, v_closure: wp.array) -> None:
    """Step 6: the closures' share of the swept impulses."""
    from .closure_direct_sparse import CLOSURE_FLOATS  # noqa: PLC0415

    buf = solver._closure_direct_sparse
    wp.launch(
        ds_sweep_closure_reaction,
        dim=buf.W * buf.KL * buf.MAXR,
        inputs=[
            *buf.closure_tables(solver),
            buf.rows_local,
            buf.sup_count,
            buf.sup_dof,
            buf.Jw,
            buf.swrow,
            buf.dofi,
            v_closure,
            solver._v_out,
            buf.KL,
            buf.MAXR,
            buf.KJ,
            CLOSURE_FLOATS,
            buf.M_D,
        ],
        outputs=[solver._impulses],
        device=solver.model.device,
    )


@wp.kernel
def ds_sweep_check_row_offset(
    world_closure_start: wp.array[int],
    connect_slot: wp.array[int],
    rows_local: wp.array[int],
    KL: int,
    R0: int,
    status: wp.array[int],
):
    """Count the worlds whose factored rows are not all within the leading ``R0`` slots (a disabled closure)."""
    world = wp.tid()
    for kl in range(KL):
        slot = connect_slot[world_closure_start[world] + kl]
        if slot < 0 or slot + rows_local[kl] > R0:
            wp.atomic_add(status, 3, 1)
            return


def allocate_row_offset_rows(solver) -> None:
    """Re-allocate the mechanism's J / Y without the factored leading rows (one articulation per world)."""
    buf = solver._closure_direct_sparse
    size, W, M, R0 = buf.size, buf.W, buf.M_D, buf.R0
    if R0 >= M:
        raise ValueError(
            f"closure_sweep_row_offset: {R0} factored rows leave no row of articulation_constraint_max={M}"
        )
    device = solver.model.device
    rows = W * (M - R0) + R0
    strides = ((M - R0) * size * 4, size * 4, 4)
    views = []
    solver._ds_row_offset_storage = []
    for _ in range(2):
        # 2-D, so no dimension passes the int32 limit (16,384 flower worlds hold 2.3e9 floats)
        base = wp.zeros((rows, size), dtype=wp.float32, device=device)
        solver._ds_row_offset_storage.append(base)
        views.append(wp.array(ptr=base.ptr, dtype=wp.float32, shape=(W, M, size), strides=strides, device=device))
    solver._J_by_size[size], solver._Y_by_size[size] = views
    solver._J_world, solver._Y_world = views
    buf.row_offset = R0


def launch_check_row_offset(solver) -> None:
    buf = solver._closure_direct_sparse
    start, slot, _geom = buf.closure_tables(solver)
    wp.launch(
        ds_sweep_check_row_offset,
        dim=buf.W,
        inputs=[start, slot, buf.rows_local, buf.KL, buf.R0],
        outputs=[buf.status],
        device=solver.model.device,
    )
