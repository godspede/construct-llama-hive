# SPDX-License-Identifier: Apache-2.0
"""Source-level regressions for the M9 staged pageable-DRAM implementation."""

from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[1]
SOURCE = (ROOT / "src" / "kv_arena" / "kv_arena_cli.cpp").read_text(encoding="utf-8")


def _write_io_source() -> str:
    match = re.search(
        r"class PipelinedStateWriteIo.*?\n};\n\nclass PipelinedStateReadIo",
        SOURCE,
        re.DOTALL,
    )
    assert match is not None
    return match.group(0)


def _read_io_source() -> str:
    match = re.search(
        r"class PipelinedStateReadIo.*?\n};\n\nstatic long long ram_save_seq",
        SOURCE,
        re.DOTALL,
    )
    assert match is not None
    return match.group(0)


def test_restore_header_accepts_cross_sequence_state():
    match = re.search(
        r"static void restore_entry\(.*?\n}\n",
        SOURCE,
        re.DOTALL,
    )
    assert match is not None
    restore = match.group(0)
    assert "stored_seq != seq" not in restore
    assert "(void) stored_seq;" in restore


def test_dma_ring_has_sixteen_slots():
    assert "static constexpr int kDmaRingSlots = 16;" in SOURCE
    assert "ggml_backend_event_t  dma_events[kDmaRingSlots] = {};" in SOURCE
    assert "% 4" not in SOURCE


def test_read_io_streams_during_state_read_and_reuses_slots():
    read_io = _read_io_source()
    assert "size_t ring_idx_ = 0;" in read_io
    assert "slot_ = (int) (ring_idx_ % kDmaRingSlots);" in read_io
    assert "if (cur_off_ == slot_bytes_) {" in read_io
    assert "if (ring_idx_ >= (size_t) kDmaRingSlots) {" in read_io
    assert "ggml_backend_event_synchronize(e_.dma_events[slot_]);" in read_io
    assert "if (cur_off_ > 0) advance_slot();" in read_io
    assert "ggml_backend_synchronize(e_.dma_stream);" in read_io


def test_read_io_packs_slices_into_pinned_slot_before_async_issue():
    read_io = _read_io_source()
    assert "const size_t n = std::min(slot_bytes_ - cur_off_, size - off);" in read_io
    assert "e_.parallel_copy(slot_ptr + cur_off_" in read_io
    assert "ggml_backend_tensor_set_async(e_.dma_stream, tensor," in read_io
    assert "stage_dma" not in read_io
    assert "parallel_memcpy" not in read_io


def test_write_tensor_uses_direct_async_ring_without_stream_sync():
    write_io = _write_io_source()
    assert "ggml_backend_tensor_get_async(e_.dma_stream, tensor," in write_io
    assert "ggml_backend_event_record(e_.dma_events[slot], e_.dma_stream);" in write_io
    assert "ggml_backend_event_synchronize(e_.dma_events[slot]);" in write_io
    assert "e_.parallel_copy(blob_.data() + pos_ + off," in write_io
    assert "ggml_backend_synchronize(e_.dma_stream);" not in write_io
    assert "stage_dma" not in write_io


def test_dma_worker_ping_pong_removed_for_persistent_copy_pool():
    assert "dma_worker" not in SOURCE
    assert "dma_mutex" not in SOURCE
    assert "dma_cv" not in SOURCE
    assert "start_dma_worker" not in SOURCE
    assert "stage_dma" not in SOURCE
    assert "void start_copy_pool() {" in SOURCE
    assert (
        "void parallel_copy(uint8_t * dst, const uint8_t * src, size_t n) {" in SOURCE
    )
