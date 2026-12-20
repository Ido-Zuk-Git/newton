# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Per-sweep convergence statistics of the Steel solve (a testing seam, off by default).

``kernel_overrides({"sweep_statistics": True})`` makes every solve record, for each world and each sweep, how far
the impulses moved in that sweep. The record is the raw material of an adaptive iteration count: it shows how fast
the sweeps converge, which row family still moves, and what a stopping rule would have done. Recording changes
neither the impulses nor the velocities, and with the seam off no kernel source changes.

For a world and a sweep ``k`` the move of row ``i`` is ``d_i = lambda_i(k) - lambda_i(k-1)`` between the post-sweep
iterates (Nesterov's lookahead is not part of the iterate). With ``m_i`` the row's effective mass [kg]:

* ``S_f = sum_{i in f} d_i^2 / m_i`` [J] for the families ``f`` normal (``N``), friction (``T``) and other (``O``);
* ``U_f = max_{i in f} |d_i| / m_i`` [m/s], the largest velocity correction of a row of the family;
* ``L_f = sum_{i in f} lambda_i^2 / m_i`` [J], the impulse scale.

The first sweep of a solve measures its move from the impulses the solve started with.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import warp as wp

from .kernels import MF_META_ROW_TYPE_MASK, PGS_CONSTRAINT_TYPE_CONTACT, PGS_CONSTRAINT_TYPE_FRICTION

# Record layout: one float32 vector of ``NUM_FIELDS`` per (world, sweep).
FIELDS = (
    "iteration",  # global sweep index of the solve (``iteration_offset`` + sweep)
    "S_N",
    "S_T",
    "S_O",
    "U_N",
    "U_T",
    "U_O",
    "L_N",
    "L_T",
    "L_O",
    "n_N",  # rows of the family that the sweep visited with a positive effective mass
    "n_T",
    "n_O",
    "age",  # Nesterov momentum age after this sweep's step (fused loop only, else 0)
    "path",  # PATH_* code of the loop that produced the record
    "pass_start",  # 1 on the first sweep of a launch, else 0
    "phase",  # row phase of the launch (0: every row family), CPU twin only
)
NUM_FIELDS = len(FIELDS)
FIELD_INDEX = {name: i for i, name in enumerate(FIELDS)}

PATH_FUSED = 1  # the one-launch colored propagation loop
PATH_GENERAL = 2  # the general matrix-free CUDA sweep
PATH_CPU = 3  # the CPU twin

# The reduction vector of a sweep: sums S_N, S_T, S_O, L_N, L_T, L_O, n_N, n_T, n_O, then maxima U_N, U_T, U_O.
REDUCTION_LENGTH = 12

DEFAULT_CAPACITY = 2048


@dataclass(frozen=True)
class SweepStatisticsConfig:
    """What the seam records.

    Attributes:
        capacity: Sweeps stored per world between two :meth:`SweepStatistics.reset` calls. Sweeps past it are
            counted in the cursor but not stored.
        snapshot_rows: Propagation rows (from row 0) whose impulses the fused loop copies after every sweep; 0 keeps
            none. The copy gives the true remaining error of a probe solve at every sweep.
    """

    capacity: int = DEFAULT_CAPACITY
    snapshot_rows: int = 0


def parse_option(value: object) -> SweepStatisticsConfig | None:
    """Read the ``sweep_statistics`` override: ``None``/``False`` (off), ``True`` (defaults) or a mapping."""
    if value is None or value is False:
        return None
    if value is True:
        return SweepStatisticsConfig()
    if isinstance(value, SweepStatisticsConfig):
        config = value
    elif isinstance(value, dict):
        unknown = set(value) - {"capacity", "snapshot_rows"}
        if unknown:
            raise ValueError(f"unknown sweep_statistics keys: {sorted(unknown)}")
        config = SweepStatisticsConfig(**value)
    else:
        raise TypeError(f"sweep_statistics must be a bool, a dict or a SweepStatisticsConfig, got {value!r}")
    if config.capacity <= 0:
        raise ValueError(f"sweep_statistics capacity must be positive, got {config.capacity}")
    if config.snapshot_rows < 0:
        raise ValueError(f"sweep_statistics snapshot_rows must be non-negative, got {config.snapshot_rows}")
    return config


class SweepStatistics:
    """Device buffers of the recorded sweeps of one solver.

    Attributes:
        log: ``(world_count, capacity, NUM_FIELDS)`` records, valid below the cursor.
        cursor: ``(world_count,)`` sweeps recorded since the last :meth:`reset`.
        prev_dense: Impulses of the dense rows after the previous sweep, ``(world_count, dense_rows)``.
        prev_free: The same for the free-body rows, ``(world_count, free_rows)``.
        prev_prop: The same for the propagation rows, ``(world_count, propagation_rows)``.
        snapshot: ``(world_count, capacity, snapshot_rows)`` propagation impulses after each sweep.
    """

    def __init__(
        self,
        config: SweepStatisticsConfig,
        world_count: int,
        dense_rows: int,
        free_rows: int,
        propagation_rows: int,
        device,
    ):
        self.config = config
        self.world_count = world_count
        self.device = device
        shape = (world_count, config.capacity, NUM_FIELDS)
        self.log = wp.zeros(shape, dtype=wp.float32, device=device)
        self.cursor = wp.zeros(world_count, dtype=wp.int32, device=device)
        self.prev_dense = wp.zeros((world_count, max(dense_rows, 1)), dtype=wp.float32, device=device)
        self.prev_free = wp.zeros((world_count, max(free_rows, 1)), dtype=wp.float32, device=device)
        self.prev_prop = wp.zeros((world_count, max(propagation_rows, 1)), dtype=wp.float32, device=device)
        snapshot_rows = min(config.snapshot_rows, propagation_rows)
        self.snapshot = wp.zeros(
            (world_count, config.capacity if snapshot_rows else 1, max(snapshot_rows, 1)),
            dtype=wp.float32,
            device=device,
        )
        self.snapshot_rows = snapshot_rows
        #: Which loops wrote records since construction (``PATH_*`` codes), for the tests and the run metadata.
        self.paths: set[int] = set()
        self._scratch = None
        self._scratch_cursor = 0

    def attach_scratch(self, scratch: wp.array, cursor_column: int) -> None:
        """Read the records from the general sweep's scratch instead of :attr:`log` (see ``_add_sweep_statistics``).

        Args:
            scratch: ``(world_count, width)`` float array the sweep writes into.
            cursor_column: Column of the record count; the records follow it.
        """
        self._scratch = scratch
        self._scratch_cursor = cursor_column
        self.paths.add(PATH_GENERAL)

    def reset(self) -> None:
        """Forget the recorded sweeps (call outside a graph capture)."""
        self.cursor.zero_()
        if self._scratch is not None:
            wp.launch(
                _reset_scratch_cursor,
                dim=self.world_count,
                inputs=[self._scratch, self._scratch_cursor],
                device=self.device,
            )

    def read(self) -> dict[str, np.ndarray]:
        """Copy the records to the host.

        Returns:
            ``records`` ``(world_count, n, NUM_FIELDS)`` with ``n`` the largest stored count, ``count`` the sweeps
            each world ran (above ``capacity`` when the log overflowed) and, with snapshots, ``snapshot``.
        """
        if self._scratch is not None:
            data = self._scratch.numpy()
            count = data[:, self._scratch_cursor].astype(np.int64)
            stored = int(min(count.max(initial=0), self.config.capacity))
            first = self._scratch_cursor + 1
            records = data[:, first : first + self.config.capacity * NUM_FIELDS].reshape(
                self.world_count, self.config.capacity, NUM_FIELDS
            )
            return {"records": records[:, :stored].copy(), "count": count}
        count = self.cursor.numpy().copy()
        stored = int(min(count.max(initial=0), self.config.capacity))
        out = {"records": self.log.numpy()[:, :stored].copy(), "count": count}
        if self.snapshot_rows:
            out["snapshot"] = self.snapshot.numpy()[:, :stored].copy()
        return out

    def read_by_name(self) -> dict[str, np.ndarray]:
        """Like :meth:`read`, with one ``(world_count, n)`` array per field name."""
        data = self.read()
        records = data.pop("records")
        data.update({name: records[:, :, i] for i, name in enumerate(FIELDS)})
        return data


@wp.kernel(enable_backward=False)
def _reset_scratch_cursor(scratch: wp.array2d[float], column: int):
    scratch[wp.tid(), column] = 0.0


# ---- device side -----------------------------------------------------------------------------------------

# Sums S_N, S_T, S_O, L_N, L_T, L_O, row counts n_N, n_T, n_O, then the maxima U_N, U_T, U_O of one sweep.
StatSums = wp.types.vector(length=REDUCTION_LENGTH, dtype=wp.float32)


@wp.func_native("""
#if defined(__CUDA_ARCH__)
    return __int_as_float(bits);
#else
    float value;
    memcpy(&value, &bits, sizeof(float));
    return value;
#endif
""")
def int_bits_as_float(bits: int) -> float: ...


@wp.func
def stat_family(row_type: int) -> int:
    """Row family of the statistics: 0 normal, 1 friction, 2 other."""
    family = int(2)
    if row_type == PGS_CONSTRAINT_TYPE_CONTACT:
        family = 0
    elif row_type == PGS_CONSTRAINT_TYPE_FRICTION:
        family = 1
    return family


@wp.func
def stat_row(sums: StatSums, row_type: int, impulse: float, previous: float, effective_mass: float) -> StatSums:
    """Add one row's move since the previous sweep to the sums."""
    if effective_mass > 0.0:
        family = stat_family(row_type)
        move = impulse - previous
        sums[family] = sums[family] + move * move / effective_mass
        sums[3 + family] = sums[3 + family] + impulse * impulse / effective_mass
        sums[6 + family] = sums[6 + family] + 1.0
        sums[9 + family] = wp.max(sums[9 + family], wp.abs(move) / effective_mass)
    return sums


@wp.func
def stat_rows(
    world: int,
    lane: int,
    stride: int,
    count: int,
    row_type: wp.array2d[int],
    effective_mass: wp.array2d[float],
    invert: bool,
    impulses: wp.array2d[float],
    previous: wp.array2d[float],
    sums: StatSums,
) -> StatSums:
    """Statistics of rows ``lane, lane + stride, ...`` below ``count``; stores the impulses as the next previous."""
    for i in range(lane, count, stride):
        lam = impulses[world, i]
        m = effective_mass[world, i]
        if invert:
            if m > 0.0:
                m = 1.0 / m
        sums = stat_row(sums, row_type[world, i], lam, previous[world, i], m)
        previous[world, i] = lam
    return sums


@wp.func
def stat_free_rows(
    world: int,
    lane: int,
    stride: int,
    count: int,
    meta: wp.array2d[int],
    impulses: wp.array2d[float],
    previous: wp.array2d[float],
    sums: StatSums,
) -> StatSums:
    """Statistics of the free-body rows; their packed metadata holds the type and the effective mass."""
    for i in range(lane, count, stride):
        lam = impulses[world, i]
        m = int_bits_as_float(meta[world, 4 * i + 1])
        t = meta[world, 4 * i + 3] & MF_META_ROW_TYPE_MASK
        sums = stat_row(sums, t, lam, previous[world, i], m)
        previous[world, i] = lam
    return sums


@wp.func
def write_record(
    log: wp.array3d[float],
    world: int,
    record: int,
    iteration: int,
    sums: StatSums,
    age: int,
    path: int,
    pass_start: int,
    phase: int,
):
    """Store one sweep's reduced sums as a record (:data:`FIELDS`); records past the capacity are dropped."""
    if record < log.shape[1]:
        log[world, record, 0] = float(iteration)
        for f in range(3):
            log[world, record, 1 + f] = sums[f]  # S
            log[world, record, 4 + f] = sums[9 + f]  # U
            log[world, record, 7 + f] = sums[3 + f]  # L
            log[world, record, 10 + f] = sums[6 + f]  # n
        log[world, record, 13] = float(age)
        log[world, record, 14] = float(path)
        log[world, record, 15] = float(pass_start)
        log[world, record, 16] = float(phase)
