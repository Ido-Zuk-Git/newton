# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""CUDA Virtual Memory Management (VMM) growable GPU buffers for SolverSteel."""

from __future__ import annotations

import ctypes
import functools
from collections.abc import Sequence

import warp as wp

_CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED = 102
_CU_MEM_ALLOCATION_TYPE_PINNED = 1
_CU_MEM_LOCATION_TYPE_DEVICE = 1
_CU_MEM_ACCESS_FLAGS_PROT_READWRITE = 3
_CU_MEM_ALLOC_GRANULARITY_MINIMUM = 0


class _CUmemLocation(ctypes.Structure):
    _fields_ = [("type", ctypes.c_int), ("id", ctypes.c_int)]


class _CUmemAllocFlags(ctypes.Structure):
    _fields_ = [
        ("compressionType", ctypes.c_ubyte),
        ("gpuDirectRDMACapable", ctypes.c_ubyte),
        ("usage", ctypes.c_ushort),
        ("reserved", ctypes.c_ubyte * 4),
    ]


class _CUmemAllocationProp(ctypes.Structure):
    _fields_ = [
        ("type", ctypes.c_int),
        ("requestedHandleTypes", ctypes.c_int),
        ("location", _CUmemLocation),
        ("win32HandleMetaData", ctypes.c_void_p),
        ("allocFlags", _CUmemAllocFlags),
    ]


class _CUmemAccessDesc(ctypes.Structure):
    _fields_ = [("location", _CUmemLocation), ("flags", ctypes.c_int)]


@functools.lru_cache(maxsize=1)
def _load_libcuda():
    for name in ("libcuda.so.1", "libcuda.so", "nvcuda.dll"):
        try:
            lib = ctypes.CDLL(name)
            # Verify VMM symbols are present on this driver.
            for sym in (
                "cuDeviceGetAttribute",
                "cuMemGetAllocationGranularity",
                "cuMemAddressReserve",
                "cuMemAddressFree",
                "cuMemCreate",
                "cuMemMap",
                "cuMemSetAccess",
                "cuMemUnmap",
                "cuMemRelease",
                "cuMemsetD8Async",
            ):
                getattr(lib, sym)
            return lib
        except (OSError, AttributeError):
            continue
    return None


def _cu_check(status: int, op: str) -> None:
    if status != 0:
        raise RuntimeError(f"CUDA VMM call {op} failed with error code {status}.")


def is_stream_capturing(stream: wp.Stream) -> bool:
    """Return True if ``stream`` (or its device) is under Warp or external CUDA stream capture."""
    if stream.is_capturing or stream.device.is_capturing:
        return True
    lib = _load_libcuda()
    if lib is None:
        return False
    status = ctypes.c_int(0)
    rc = lib.cuStreamIsCapturing(ctypes.c_void_p(stream.cuda_stream), ctypes.byref(status))
    return rc == 0 and status.value != 0


def is_vmm_supported(device: wp.Device) -> bool:
    """Return True when ``device`` is a CUDA device supporting driver VMM."""
    if not device.is_cuda:
        return False
    lib = _load_libcuda()
    if lib is None:
        return False
    with wp.ScopedDevice(device):
        _ = wp.empty(1, dtype=wp.int32, device=device)
        supported = ctypes.c_int(0)
        res = lib.cuDeviceGetAttribute(
            ctypes.byref(supported),
            ctypes.c_int(_CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED),
            ctypes.c_int(device.ordinal),
        )
        return res == 0 and supported.value != 0


def vmm_allocation_granularity(device: wp.Device) -> int:
    """Return the minimum CUDA VMM allocation granularity in bytes for ``device``."""
    lib = _load_libcuda()
    if lib is None:
        raise RuntimeError("CUDA driver VMM library is unavailable.")
    prop = _make_alloc_prop(device.ordinal)
    gran = ctypes.c_size_t(0)
    with wp.ScopedDevice(device):
        _cu_check(
            lib.cuMemGetAllocationGranularity(
                ctypes.byref(gran),
                ctypes.byref(prop),
                ctypes.c_int(_CU_MEM_ALLOC_GRANULARITY_MINIMUM),
            ),
            "cuMemGetAllocationGranularity",
        )
    return int(gran.value)


class CudaVmmBuffer:
    """Virtual-memory-backed GPU buffer that reserves address space and commits 2 MiB pages on demand."""

    def __init__(self, virtual_bytes: int, device: wp.Device, *, init_byte: int = 0):
        if virtual_bytes <= 0:
            raise ValueError(f"virtual_bytes must be positive, got {virtual_bytes}.")
        if not is_vmm_supported(device):
            raise RuntimeError(f"CUDA VMM is not supported on device {device}.")
        self._lib = _load_libcuda()
        self.device = device
        self._init_byte = int(init_byte) & 0xFF
        self._prop = _make_alloc_prop(device.ordinal)
        self._access = _CUmemAccessDesc(
            location=_CUmemLocation(type=_CU_MEM_LOCATION_TYPE_DEVICE, id=device.ordinal),
            flags=_CU_MEM_ACCESS_FLAGS_PROT_READWRITE,
        )
        self.granularity = vmm_allocation_granularity(device)
        self.virtual_bytes = _align_up(int(virtual_bytes), self.granularity)
        self._mapped_bytes = 0
        self._chunks: list[tuple[int, int, ctypes.c_uint64]] = []
        self._closed = False

        base = ctypes.c_uint64(0)
        with wp.ScopedDevice(device):
            _cu_check(
                self._lib.cuMemAddressReserve(
                    ctypes.byref(base),
                    ctypes.c_size_t(self.virtual_bytes),
                    ctypes.c_size_t(self.granularity),
                    ctypes.c_uint64(0),
                    ctypes.c_uint64(0),
                ),
                "cuMemAddressReserve",
            )
        self.base_ptr = int(base.value)

    @property
    def resident_bytes(self) -> int:
        return self._mapped_bytes

    @property
    def closed(self) -> bool:
        return self._closed

    def stage_map(self, byte_count: int, *, stream: wp.Stream) -> tuple[int, int, ctypes.c_uint64] | None:
        """Map and zero-initialize new tail pages up to ``byte_count``; returns a staged chunk for commit/rollback."""
        if self._closed:
            raise RuntimeError("Cannot map a closed CudaVmmBuffer.")
        if byte_count > self.virtual_bytes:
            raise ValueError(f"Requested {byte_count} bytes exceeds virtual reservation {self.virtual_bytes}.")
        if byte_count <= self._mapped_bytes:
            return None
        new_mapped = _align_up(int(byte_count), self.granularity)
        delta = new_mapped - self._mapped_bytes
        offset_ptr = self.base_ptr + self._mapped_bytes
        handle = ctypes.c_uint64(0)
        created = False
        mapped = False
        memset_queued = False
        try:
            with wp.ScopedDevice(self.device):
                _cu_check(
                    self._lib.cuMemCreate(
                        ctypes.byref(handle),
                        ctypes.c_size_t(delta),
                        ctypes.byref(self._prop),
                        ctypes.c_uint64(0),
                    ),
                    "cuMemCreate",
                )
                created = True
                _cu_check(
                    self._lib.cuMemMap(
                        ctypes.c_uint64(offset_ptr),
                        ctypes.c_size_t(delta),
                        ctypes.c_size_t(0),
                        handle,
                        ctypes.c_uint64(0),
                    ),
                    "cuMemMap",
                )
                mapped = True
                _cu_check(
                    self._lib.cuMemSetAccess(
                        ctypes.c_uint64(offset_ptr),
                        ctypes.c_size_t(delta),
                        ctypes.byref(self._access),
                        ctypes.c_size_t(1),
                    ),
                    "cuMemSetAccess",
                )
                _cu_check(
                    self._lib.cuMemsetD8Async(
                        ctypes.c_uint64(offset_ptr),
                        ctypes.c_ubyte(self._init_byte),
                        ctypes.c_size_t(delta),
                        ctypes.c_void_p(int(stream.cuda_stream)),
                    ),
                    "cuMemsetD8Async",
                )
                memset_queued = True
        except Exception:
            if memset_queued:
                wp.synchronize_stream(stream)
            if mapped:
                self._lib.cuMemUnmap(ctypes.c_uint64(offset_ptr), ctypes.c_size_t(delta))
            if created:
                self._lib.cuMemRelease(handle)
            raise
        return (offset_ptr, delta, handle)

    def commit_staged(self, chunk: tuple[int, int, ctypes.c_uint64]) -> None:
        self._chunks.append(chunk)
        self._mapped_bytes += chunk[1]

    def rollback_staged(self, chunk: tuple[int, int, ctypes.c_uint64], *, stream: wp.Stream) -> None:
        """Quiesce any queued memset on ``stream``, then unmap and release a staged chunk."""
        offset_ptr, delta, handle = chunk
        with wp.ScopedDevice(self.device):
            wp.synchronize_stream(stream)
            self._lib.cuMemUnmap(ctypes.c_uint64(offset_ptr), ctypes.c_size_t(delta))
            self._lib.cuMemRelease(handle)

    def view(
        self,
        shape: tuple[int, ...],
        dtype,
        *,
        strides: tuple[int, ...] | None = None,
    ) -> wp.array:
        if self._closed:
            raise RuntimeError("Cannot create view on a closed CudaVmmBuffer.")
        return wp.array(
            ptr=self.base_ptr,
            dtype=dtype,
            shape=shape,
            strides=strides,
            capacity=self.virtual_bytes,
            copy=False,
            device=self.device,
        )

    def close(self, *, streams: Sequence[wp.Stream] = (), best_effort: bool = False) -> None:
        if self._closed:
            return
        first_err: Exception | None = None
        with wp.ScopedDevice(self.device):
            for st in streams:
                wp.synchronize_stream(st)
            wp.synchronize_device(self.device)
            remaining = []
            for offset_ptr, delta, handle in reversed(self._chunks):
                rc_unmap = self._lib.cuMemUnmap(ctypes.c_uint64(offset_ptr), ctypes.c_size_t(delta))
                rc_rel = self._lib.cuMemRelease(handle)
                if rc_unmap != 0 or rc_rel != 0:
                    remaining.append((offset_ptr, delta, handle))
                    if first_err is None:
                        if rc_unmap != 0:
                            first_err = RuntimeError(f"cuMemUnmap failed with CUDA error {rc_unmap}")
                        else:
                            first_err = RuntimeError(f"cuMemRelease failed with CUDA error {rc_rel}")
            self._chunks = list(reversed(remaining))
            self._mapped_bytes = sum(delta for _, delta, _ in self._chunks)
            if self.base_ptr and not self._chunks:
                rc_free = self._lib.cuMemAddressFree(
                    ctypes.c_uint64(self.base_ptr), ctypes.c_size_t(self.virtual_bytes)
                )
                if rc_free == 0:
                    self.base_ptr = 0
                elif first_err is None:
                    first_err = RuntimeError(f"cuMemAddressFree failed with CUDA error {rc_free}")
        if first_err is not None and not best_effort:
            raise first_err
        if first_err is None:
            self._closed = True

    def __del__(self) -> None:
        try:
            self.close(best_effort=True)
        except Exception:
            pass


class CudaVmmBufferGroup:
    """Atomically grows a group of same-row-count CudaVmmBuffers with full stream/event ordering and rollback."""

    def __init__(self, device: wp.Device, entries: Sequence[tuple[CudaVmmBuffer, int]]):
        self.device = device
        self._entries: list[tuple[CudaVmmBuffer, int]] = list(entries)
        self._init_event = wp.Event(device)

    @property
    def virtual_bytes(self) -> int:
        return sum(buf.virtual_bytes for buf, _ in self._entries)

    @property
    def resident_bytes(self) -> int:
        return sum(buf.resident_bytes for buf, _ in self._entries)

    def ensure_mapped_elements(
        self,
        element_count: int,
        *,
        stream: wp.Stream | None = None,
        consumer_streams: Sequence[wp.Stream] = (),
        _fail_on_index: int | None = None,
    ) -> int:
        """Atomically map and zero all buffers in the group up to ``element_count`` elements."""
        if not self._entries:
            return 0
        init_stream = stream if stream is not None else wp.get_stream(self.device)
        # Join all consumer streams before mutating page tables.
        seen_streams = {int(init_stream.cuda_stream)}
        with wp.ScopedDevice(self.device):
            for cs in consumer_streams:
                if cs is not None and int(cs.cuda_stream) not in seen_streams:
                    wp.synchronize_stream(cs)
                    seen_streams.add(int(cs.cuda_stream))
            staged: list[tuple[CudaVmmBuffer, tuple[int, int, ctypes.c_uint64]]] = []
            try:
                for idx, (buf, bytes_per_elem) in enumerate(self._entries):
                    if _fail_on_index is not None and idx == _fail_on_index:
                        raise RuntimeError(f"Injected VMM failure on buffer index {idx}.")
                    chunk = buf.stage_map(int(element_count) * bytes_per_elem, stream=init_stream)
                    if chunk is not None:
                        staged.append((buf, chunk))
                if staged:
                    init_stream.record_event(self._init_event)
                    for cs in consumer_streams:
                        if cs is not None and int(cs.cuda_stream) != int(init_stream.cuda_stream):
                            cs.wait_event(self._init_event)
            except Exception:
                for buf, chunk in reversed(staged):
                    buf.rollback_staged(chunk, stream=init_stream)
                raise
            delta_total = 0
            for buf, chunk in staged:
                buf.commit_staged(chunk)
                delta_total += chunk[1]
            return delta_total

    def close(self, *, streams: Sequence[wp.Stream] = ()) -> None:
        for buf, _ in self._entries:
            buf.close(streams=streams)


def _make_alloc_prop(ordinal: int) -> _CUmemAllocationProp:
    prop = _CUmemAllocationProp()
    prop.type = _CU_MEM_ALLOCATION_TYPE_PINNED
    prop.requestedHandleTypes = 0
    prop.location.type = _CU_MEM_LOCATION_TYPE_DEVICE
    prop.location.id = int(ordinal)
    return prop


def _align_up(value: int, alignment: int) -> int:
    return ((value + alignment - 1) // alignment) * alignment
