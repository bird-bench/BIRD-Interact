import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


SCRIPT = Path(__file__).resolve().parents[1] / "combine_public_with_gt.py"


class OutputPathTests(unittest.TestCase):
    def run_combine(self, public, gt, output):
        return subprocess.run(
            [sys.executable, str(SCRIPT), str(public), str(gt), str(output)],
            capture_output=True,
            text=True,
        )

    def write_fixture(self, root):
        public = root / "public.jsonl"
        gt = root / "gt.jsonl"
        public.write_text('{"instance_id": "fixture", "question": "Example?"}\n')
        gt.write_text('{"instance_id": "fixture", "sol_sql": ["SELECT 1"]}\n')
        return public, gt

    def test_rejects_own_input_as_output(self):
        for input_index, alternate_spelling in ((0, False), (1, False), (0, True)):
            with (
                self.subTest(input_index=input_index, alternate=alternate_spelling),
                tempfile.TemporaryDirectory() as tmp,
            ):
                public, gt = self.write_fixture(Path(tmp))
                before = public.read_bytes(), gt.read_bytes()

                output = (public, gt)[input_index]
                if alternate_spelling:
                    output = f"{output.parent}/./{output.name}"
                result = self.run_combine(public, gt, output)

                self.assertNotEqual(result.returncode, 0)
                self.assertIn("must not overwrite", result.stderr)
                self.assertEqual((public.read_bytes(), gt.read_bytes()), before)

    def test_rejects_links_to_either_input(self):
        for input_index, link in ((0, os.symlink), (1, os.link)):
            with (
                self.subTest(input_index=input_index),
                tempfile.TemporaryDirectory() as tmp,
            ):
                root = Path(tmp)
                public, gt = self.write_fixture(root)
                output = root / "link.jsonl"
                try:
                    link((public, gt)[input_index], output)
                except (OSError, NotImplementedError) as exc:
                    self.skipTest(f"filesystem cannot create the requested link: {exc}")
                before = public.read_bytes(), gt.read_bytes()

                result = self.run_combine(public, gt, output)

                self.assertNotEqual(result.returncode, 0)
                self.assertIn("must not overwrite", result.stderr)
                self.assertEqual((public.read_bytes(), gt.read_bytes()), before)

    def test_merges_into_a_separate_output(self):
        for output_exists in (False, True):
            with (
                self.subTest(output_exists=output_exists),
                tempfile.TemporaryDirectory() as tmp,
            ):
                root = Path(tmp)
                public, gt = self.write_fixture(root)
                output = root / "combined.jsonl"
                if output_exists:
                    output.write_text("old output\n")
                before = public.read_bytes(), gt.read_bytes()

                result = self.run_combine(public, gt, output)

                self.assertEqual(result.returncode, 0, result.stderr)
                merged = json.loads(output.read_text())
                self.assertEqual(merged["question"], "Example?")
                self.assertEqual(merged["sol_sql"], ["SELECT 1"])
                self.assertEqual((public.read_bytes(), gt.read_bytes()), before)
