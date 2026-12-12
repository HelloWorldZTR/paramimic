"""Exercise checkpoint publication and log recovery across interrupted sessions."""

from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from paramimic.training.run_store import RunStore


class RunStoreTests(unittest.TestCase):
    def test_resume_committed_prefix(self):
        with tempfile.TemporaryDirectory() as location:
            with RunStore.open(location, False) as (store, _):
                store.log('{"step":1}')
                store.checkpoint(dict(step=1))
                store.log('{"step":2}')
                store.checkpoint(dict(step=2))
                store.log('{"step":3}')
                store.metrics.write(b'{"step":')
            with RunStore.open(location, True) as (store, snapshot):
                self.assertEqual(snapshot["step"], 2)
                store.restore_log(snapshot["metric_bytes"])
                store.log('{"step":3}')
            self.assertEqual(
                (Path(location) / "train.jsonl").read_text().splitlines(),
                ['{"step":1}', '{"step":2}', '{"step":3}'],
            )
