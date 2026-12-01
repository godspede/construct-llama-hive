# SPDX-License-Identifier: Apache-2.0
"""Regression checks for the M10 WHT KV-state CLI fixes."""

from pathlib import Path


def test_ikv_wht_cli_handles_sequence_header_and_prompt_tie():
    source = (
        Path(__file__).resolve().parents[1] / "src/ikv_wht/ikv_wht_cli.cpp"
    ).read_text(encoding="utf-8")
    quantizer = source[
        source.index("void quantize_state_rows") : source.index("RunResult run_model")
    ]
    assert "0xaf143cd8u" in quantizer
    assert "(void)take_i32(); // seq_id" in quantizer
    assert 'The secret passphrase is";' in source
    assert "\\nAnswer:" not in source
