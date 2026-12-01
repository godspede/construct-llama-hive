# SPDX-License-Identifier: Apache-2.0
"""CPU-only unit tests for the M8 offline report generator.

The tests build the report into a temporary directory.  They never touch the
network, a GPU or the model.  Run with::

    python -m unittest discover -s tests -p "test_m8_report_unit.py"
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import re
import shutil
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "build_report.py"

_SPEC = importlib.util.spec_from_file_location("build_report_m8", SCRIPT)
assert _SPEC is not None and _SPEC.loader is not None
report = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(report)

DRIVE_RE = r"(?<![A-Za-z])[A-Za-z]:[\\/]"
HTTP = "http" + "://"
HTTPS = "https" + "://"
FIXED_WIDTH_RE = re.compile(r"(?<![-a-zA-Z])width\s*:\s*([0-9.]+)px")


class M8ReportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory()
        cls.tmp = Path(cls._tmp.name)
        cls.html_path = cls.tmp / "report.html"
        cls.md_path = cls.tmp / "report.md"
        cls.progress_path = cls.tmp / "progress.html"
        cls.head_path = cls.tmp / "progress.json"
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = report.main(
                [
                    "--results-dir",
                    str(ROOT / "results"),
                    "--out-html",
                    str(cls.html_path),
                    "--out-md",
                    str(cls.md_path),
                    "--progress-out",
                    str(cls.progress_path),
                    "--progress-head",
                    str(cls.head_path),
                ]
            )
        cls.exit_code = code
        cls.stdout = out.getvalue()
        cls.html = cls.html_path.read_text(encoding="utf-8")
        cls.md = cls.md_path.read_text(encoding="utf-8")

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    def test_build_exit_code(self) -> None:
        self.assertEqual(self.exit_code, 0)
        self.assertIn("html:", self.stdout)

    def test_html_is_large_and_self_contained(self) -> None:
        self.assertGreaterEqual(len(self.html.encode("utf-8")), 25_000)
        self.assertIn(
            '<meta name="viewport" content="width=device-width, initial-scale=1">',
            self.html,
        )

    def test_required_markers(self) -> None:
        for marker in (
            "Palimpsest",
            "encode_set",
            "Board_KV",
            "latent_post",
            "Canary",
            "width=device-width",
            "22,039 MiB <= 22,323 MiB",
            "240k + 3 x 90k = 510k",
            "warm 100k TTFT < 1.0 s",
            "R=64",
            "W=1024",
            "HiveLeakException",
            "leak_invariant_violation",
            "P_mon",
            "P_orth",
            "log_monitored_post",
            "AUC",
            "eps 0.05",
            "eps 0.10",
            "eps 0.25",
            "hive_create_session",
            "Palimpsest.Hive.InklingHiveClient",
        ):
            with self.subTest(marker=marker):
                self.assertIn(marker, self.html)

    def test_day_and_dusk_palettes(self) -> None:
        for colour in (
            "#fbfaf2",
            "#ffffff",
            "#f4f8e4",
            "#e3dcc4",
            "#1c2024",
            "#4f5f8c",
            "#dde6a8",
            "#a8324d",
            "#efe7cf",
        ):
            self.assertIn(colour, self.html)
        for colour in (
            "#141b29",
            "#182136",
            "#212c45",
            "#e6e9f2",
            "#e2d3a4",
            "#b3bb7c",
        ):
            self.assertIn(colour, self.html)
        self.assertIn('data-theme="day"', self.html)
        self.assertIn('id="theme-toggle"', self.html)

    def test_no_external_or_private_references(self) -> None:
        private_tokens = (
            "person" + "ae",
            "tail" + "net",
            "famel" + "os." + "local",
        )
        for token in (HTTP, HTTPS) + private_tokens:
            with self.subTest(token=token):
                self.assertNotIn(token, self.html)
                self.assertNotIn(token, self.md)
        self.assertIsNone(
            re.search(DRIVE_RE, self.html), "drive letter leaked into HTML"
        )
        self.assertIsNone(
            re.search(DRIVE_RE, self.md), "drive letter leaked into Markdown"
        )
        self.assertNotIn("url(", self.html.lower())

    def test_no_fixed_width_over_360_outside_media(self) -> None:
        for match in FIXED_WIDTH_RE.finditer(self.html):
            self.assertLessEqual(float(match.group(1)), 360.0, match.group(0))

    def test_interactive_controls(self) -> None:
        for element_id in (
            "play-btn",
            "prev-btn",
            "next-btn",
            "chapter-pills",
            "swap-system",
            "leak-test",
            "leak-badge",
            "bar-auto",
            "bar-prefix",
            "bar-hive",
            "context-view",
            "theme-toggle",
            "roc-readout",
        ):
            with self.subTest(element_id=element_id):
                self.assertIn(f'id="{element_id}"', self.html)
        for tool in ("shell", "write_file", "board", "spawn_gate"):
            self.assertIn(f'data-tool="{tool}"', self.html)
        for index in range(6):
            self.assertIn(f'id="turn-{index}"', self.html)
        self.assertEqual(self.html.count('class="pill eps-btn"'), 3)

    def test_markdown_companion(self) -> None:
        self.assertIn("# Inkling Hive", self.md)
        for marker in ("Palimpsest", "Board_KV", "latent_post", "Canary", "MCP"):
            with self.subTest(marker=marker):
                self.assertIn(marker, self.md)
        self.assertGreaterEqual(len(self.md.encode("utf-8")), 2_500)

    def test_progress_page_and_head(self) -> None:
        head = json.loads(self.head_path.read_text(encoding="utf-8"))
        self.assertEqual(
            set(head),
            {
                "slug",
                "title",
                "headline",
                "rendered_at",
                "inputs_as_of",
                "stale_after",
                "refresh",
                "warnings",
            },
        )
        self.assertEqual(head["slug"], "inkling-hive-report")
        self.assertIsInstance(head["warnings"], list)
        self.assertIsInstance(head["refresh"], int)
        self.assertGreater(head["refresh"], 0)
        progress = self.progress_path.read_text(encoding="utf-8")
        self.assertIn('content="width=device-width, initial-scale=1"', progress)
        self.assertIn("Input warnings", progress)
        for match in FIXED_WIDTH_RE.finditer(progress):
            self.assertLessEqual(float(match.group(1)), 360.0, match.group(0))
        self.assertNotIn(HTTP, progress)
        self.assertNotIn(HTTPS, progress)
        self.assertIsNone(re.search(DRIVE_RE, progress))

    def test_basename_sanitizer(self) -> None:
        self.assertEqual(report.basename("/opt/models/x.gguf"), "x.gguf")
        windows_like = "".join(["\\", "models", "\\", "y.gguf"])
        self.assertEqual(report.basename(windows_like), "y.gguf")
        self.assertEqual(report.basename(""), "")
        self.assertEqual(report.basename(None), "")

    def test_missing_summary_fails_loudly(self) -> None:
        with tempfile.TemporaryDirectory() as empty:
            with self.assertRaises(report.MissingMeasurement) as ctx:
                report.build(ROOT, Path(empty))
        self.assertIn("m1_swarm_max/summary.json", str(ctx.exception))

    def test_missing_key_names_file_and_key(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_name:
            results = Path(tmp_name) / "results"
            shutil.copytree(ROOT / "results", results)
            path = results / "m4_board_kv" / "summary.json"
            data = json.loads(path.read_text(encoding="utf-8"))
            del data["reader_dist_ms_mean"]
            path.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaises(report.MissingMeasurement) as ctx:
                report.build(ROOT, results)
        self.assertIn("m4_board_kv/summary.json", str(ctx.exception))
        self.assertIn("reader_dist_ms_mean", str(ctx.exception))

    def test_reader_chart_is_not_a_synthetic_series(self) -> None:
        self.assertIn("per-reader samples not recorded", self.html)
        self.assertNotIn("hist-bar", self.html.split("</style>", 1)[-1])

    def test_path_redaction_on_fixture(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_name:
            results = Path(tmp_name) / "results"
            shutil.copytree(ROOT / "results", results)
            path = results / "m1_swarm_max" / "summary.json"
            data = json.loads(path.read_text(encoding="utf-8"))
            data["model"] = chr(90) + ":\\" + "zzsecret" + "\\models\\x.gguf"
            path.write_text(json.dumps(data), encoding="utf-8")
            html_text, md_text, _metrics, _progress, _head, _warnings = report.build(
                ROOT, results
            )
        self.assertNotIn(chr(90) + ":", html_text)
        self.assertNotIn(chr(90) + ":", md_text)
        self.assertNotIn("zzsecret", html_text)


if __name__ == "__main__":
    unittest.main()
