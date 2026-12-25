import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest

from dev.tools.refresh_model_receipt import refresh


class ReceiptRefreshTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.package = Path(self.tmp.name).resolve()
        self.name = 'target/weights'
        self.blob = self.package / 'blobs' / self.name
        self.blob.parent.mkdir(parents=True)
        self.blob.write_bytes(b'weights')
        self.blob.chmod(0o400)
        st = self.blob.stat()
        self.pin = hashlib.sha256(b'weights').hexdigest()
        entry = dict(path=str(self.blob), digest=self.pin, bytes=st.st_size,
                     ctime_ns=st.st_ctime_ns, mtime_ns=st.st_mtime_ns)
        raw = json.dumps({'files': {self.name: entry}}).encode()
        model_hash = hashlib.sha256(raw).hexdigest()
        self.root = self.package / 'models' / '.resolved' / model_hash
        self.link = self.root / self.name
        self.link.parent.mkdir(parents=True)
        self.link.symlink_to(self.blob)
        (self.root / 'model.json').write_bytes(raw)
        self.baseline = self.package / 'verified.baseline.json'
        self.active = self.package / 'verified.json'
        self.receipt = dict(root=str(self.root), model_json_sha256=model_hash, files={self.name: dict(
            digest=self.pin, dev=st.st_dev + 100, ino=st.st_ino, size=st.st_size,
            ctime_ns=st.st_ctime_ns, mtime_ns=st.st_mtime_ns)})
        self.calls = 0
        self.stage_baseline()

    def stage_baseline(self):
        raw = json.dumps(self.receipt).encode()
        self.baseline.unlink(missing_ok=True)
        self.baseline.write_bytes(raw)
        self.baseline.chmod(0o400)
        self.active.write_bytes(raw)
        self.active.chmod(0o600)
        self.baseline_pin = hashlib.sha256(raw).hexdigest()

    def verify(self, root, *, full):
        assert full and root == self.root
        self.calls += 1
        if hashlib.sha256(self.blob.read_bytes()).hexdigest() != self.pin:
            raise ValueError('content hash mismatch')

    def run_refresh(self):
        return refresh(self.root, self.baseline_pin, self.verify)

    def test_device_change_rehashes_then_reuses_current_receipt(self):
        result = self.run_refresh()
        self.assertEqual(self.calls, 1)
        self.assertEqual(result, hashlib.sha256(self.active.read_bytes()).hexdigest())
        self.assertEqual(json.loads(self.active.read_bytes())['files'][self.name]['dev'], self.blob.stat().st_dev)
        self.assertEqual(self.run_refresh(), result)
        self.assertEqual(self.calls, 1)

    def test_current_baseline_does_not_rehash(self):
        self.receipt['files'][self.name]['dev'] = self.blob.stat().st_dev
        self.stage_baseline()
        self.assertEqual(self.run_refresh(), self.baseline_pin)
        self.assertEqual(self.calls, 0)

    def test_wrong_inode_cannot_be_rebound(self):
        self.receipt['files'][self.name]['ino'] += 1
        self.stage_baseline()
        with self.assertRaisesRegex(ValueError, 'ino'):
            self.run_refresh()
        self.assertEqual(self.calls, 0)

    def test_failed_full_hash_preserves_active_receipt(self):
        before = self.active.read_bytes()
        self.pin = '0' * 64  # Simulate full-hash rejection after metadata passed.
        with self.assertRaisesRegex(ValueError, 'hash mismatch'):
            self.run_refresh()
        self.assertEqual(self.calls, 1)
        self.assertEqual(self.active.read_bytes(), before)

    def test_metadata_change_during_full_hash_preserves_active_receipt(self):
        before = self.active.read_bytes()
        def mutate(root, *, full):
            self.verify(root, full=full)
            os.utime(self.blob, ns=(0, 0))
        with self.assertRaisesRegex(ValueError, 'changed'):
            refresh(self.root, self.baseline_pin, mutate)
        self.assertEqual(self.active.read_bytes(), before)

    def test_changed_symlink_is_rejected(self):
        self.link.unlink()
        self.link.symlink_to(self.blob.parent / '.' / 'wrong')
        with self.assertRaisesRegex(ValueError, 'link'):
            self.run_refresh()

    def test_modified_pinned_baseline_is_rejected(self):
        self.baseline.chmod(0o600)
        self.baseline.write_bytes(self.baseline.read_bytes() + b'\n')
        self.baseline.chmod(0o400)
        with self.assertRaisesRegex(ValueError, 'baseline'):
            self.run_refresh()
        self.assertEqual(self.calls, 0)


if __name__ == '__main__':
    unittest.main()
