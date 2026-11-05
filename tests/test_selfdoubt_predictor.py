import json
import tempfile
import unittest
from pathlib import Path

from predictors import selfdoubt


class SelfDoubtPredictorTests(unittest.TestCase):
    def test_per_step_raw_hvr(self) -> None:
        artifact = {
            "stage2_hedge_markers": ["maybe"],
            "stage2_verify_markers": ["check"],
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            artifact_path = Path(tmpdir) / "artifact.json"
            artifact_path.write_text(json.dumps(artifact), encoding="utf-8")
            selfdoubt.configure_artifact_path(str(artifact_path))

            trace = {
                "steps": [
                    {"step_id": 0, "thought": "maybe this works"},
                    {"step_id": 1, "thought": "check this now"},
                    {"step_id": 2, "thought": "maybe check this"},
                ]
            }
            pred = selfdoubt.extract(trace)

            self.assertAlmostEqual(pred["values"]["0"], 1.0)
            self.assertAlmostEqual(pred["values"]["1"], 0.0)
            self.assertAlmostEqual(pred["values"]["2"], 0.5)

    def test_per_step_zsum(self) -> None:
        artifact = {
            "stage2_hedge_markers": ["maybe"],
            "stage2_verify_markers": ["check"],
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            artifact_path = Path(tmpdir) / "artifact.json"
            artifact_path.write_text(json.dumps(artifact), encoding="utf-8")
            selfdoubt.configure_artifact_path(str(artifact_path))

            trace = {
                "steps": [
                    {"step_id": 0, "thought": "maybe maybe", "verbalized_confidence": 0.3},  # hvr=2
                    {"step_id": 1, "thought": "check", "verbalized_confidence": 0.6},        # hvr=0
                    {"step_id": 2, "thought": "", "verbalized_confidence": 0.9},             # hvr=0
                ]
            }
            pred = selfdoubt.extract_zsum(trace)
            values = pred["values"]
            self.assertEqual(set(values.keys()), {"0", "1", "2"})
            # lower-confidence/high-hvr step should be lower zsum than clearer steps
            self.assertLess(values["0"], values["1"])
            self.assertLess(values["0"], values["2"])


if __name__ == "__main__":
    unittest.main()
