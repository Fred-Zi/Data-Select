import hashlib
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest


SCRIPT = Path(__file__).resolve().parents[1] / 'scripts/migrate_selection_state.py'


class FeatureSnapshotTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.method = self.root / 'tive_autodl'
        self.manifest = self.root / 'snapshot.json'
        self.dest = self.root / 'dest'
        for name in ('environment.lock', 'source_lock.json', 'configs/base_lock.json', 'configs/run.json',
                     'manifests/catalog.sqlite', 'manifests/warm.npy', 'manifests/features.npy', 'manifests/dev.npy',
                     'adapters/warm/adapter_config.json', 'adapters/warm/adapter_model.safetensors',
                     'results/warm/000000.json', 'results/features/000000.npz', 'results/features/000001.npz',
                     'results/features/000002.npz.part', 'configs/ssh_known_hosts'):
            self.file(name, b'fixture')
        sha = hashlib.sha256(b'fixture').hexdigest()
        self.file('manifests/plan.json', {'N': 300, 'K': 30, 'warm': 1, 'catalog_sha256': sha,
                                        'orders': dict.fromkeys(('warm', 'features', 'dev'), sha)})
        self.file('results/warm/done.json', {'n': 1, 'blocks': 1, 'order': sha, 'adapter': sha})
        self.fence(1)

    def file(self, name, contents):
        path = self.method / name
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(contents if isinstance(contents, bytes) else json.dumps(contents).encode())

    def fence(self, blocks):
        self.file('progress.json', {'stage': 'features', 'committed_blocks': blocks, 'total_blocks': 3,
                                   'committed_rows': blocks * 128, 'target': 300})

    def run_cmd(self, *args, success=True):
        proc = subprocess.run([sys.executable, str(SCRIPT), *map(str, args)], capture_output=True, text=True)
        if success:
            self.assertEqual(proc.returncode, 0, proc.stderr)
        else:
            self.assertNotEqual(proc.returncode, 0, proc.stdout)
        return proc

    def freeze(self, *args, success=True):
        return self.run_cmd('freeze', '--source-root', self.root, '--methods', 'tive',
                            '--manifest', self.manifest, *args, success=success)

    def transfer(self, success=True):
        return self.run_cmd('transfer', '--source-root', self.root, '--manifest', self.manifest,
                            '--dest', self.dest, success=success)

    def test_only_committed_blocks_and_valid_warm_state_are_exported(self):
        self.freeze()
        old = self.manifest.read_bytes()
        snapshot = json.loads(old)
        self.assertEqual(snapshot['progress']['tive']['rows'], 128)
        self.assertEqual({s for s in snapshot['files']['tive'] if s.startswith('results/features/')},
                         {'results/features/000000.npz'})
        self.assertNotIn('configs/ssh_known_hosts', snapshot['files']['tive'])
        self.file('adapters/warm/adapter_model.safetensors', b'bad')
        self.freeze('--reuse', self.manifest, success=False)
        self.assertEqual(self.manifest.read_bytes(), old)

    @unittest.skipUnless(shutil.which('rsync'), 'requires rsync')
    def test_incremental_transfer_verifies_without_overwriting_existing_blocks(self):
        self.freeze()
        self.transfer()
        first = self.dest / 'tive/results/features/000000.npz'
        stamp = first.stat().st_mtime_ns
        self.fence(2)
        self.freeze('--reuse', self.manifest)
        self.transfer()
        self.assertEqual(first.stat().st_mtime_ns, stamp)
        self.assertTrue((first.parent / '000001.npz').is_file())
        self.run_cmd('verify', '--state-root', self.dest)
        first.write_bytes(b'broken!')
        active = (self.dest / 'selection-snapshot.json').read_bytes()
        self.transfer(success=False)
        self.assertEqual(first.read_bytes(), b'broken!')
        self.assertEqual((self.dest / 'selection-snapshot.json').read_bytes(), active)
        self.run_cmd('verify', '--state-root', self.dest, success=False)

    def make_archives(self):
        checkpoints = self.root / 'checkpoints'
        parts = checkpoints / 'tive'
        parts.mkdir(parents=True)
        self.freeze()
        snapshot = json.loads(self.manifest.read_bytes())
        for item in snapshot['files']['tive'].values():
            del item['stamp']  # Public branch manifest omits machine-local cache metadata.
        (checkpoints / 'selection-state.json').write_text(json.dumps(snapshot))
        files = list(snapshot['files']['tive'])
        for i, subset in enumerate((files[::2], files[1::2])):
            with tarfile.open(parts / f'part-{i:03}.tar.gz', 'w:gz') as tar:
                for name in subset:
                    tar.add(self.method / name, arcname=name, recursive=False)
        return checkpoints

    def restore(self, checkpoints, success=True):
        return self.run_cmd('restore', '--state-root', self.dest, '--checkpoint-dir', checkpoints,
                            '--methods', 'tive', success=success)

    def test_restore_without_stamp_preserves_existing_and_extra_blocks(self):
        checkpoints = self.make_archives()
        self.restore(checkpoints)
        first = self.dest / 'tive/results/features/000000.npz'
        stamp = first.stat().st_mtime_ns
        extra = first.parent / '000001.npz'
        extra.write_bytes(b'new independent feature')
        self.restore(checkpoints)
        self.assertEqual(first.stat().st_mtime_ns, stamp)
        self.assertEqual(extra.read_bytes(), b'new independent feature')
        self.run_cmd('verify', '--state-root', self.dest)

    def test_restore_rejects_pointer_missing_duplicate_and_nonregular_members(self):
        checkpoints = self.make_archives()
        part = checkpoints / 'tive/part-001.tar.gz'
        original = part.read_bytes()
        part.write_bytes(b'version https://git-lfs.github.com/spec/v1\noid sha256:...\n')
        self.assertIn('git lfs pull', self.restore(checkpoints, success=False).stderr)
        part.unlink()
        self.assertIn('missing', self.restore(checkpoints, success=False).stderr)
        part.write_bytes(original)
        last = part.with_name('part-002.tar.gz')
        for name, link in [('results/warm/done.json', False), ('../escape', False), ('adapters/warm/new', True)]:
            with self.subTest(name=name):
                with tarfile.open(last, 'w:gz') as tar:
                    item = tarfile.TarInfo(name)
                    if link:
                        item.type = tarfile.SYMTYPE
                        item.linkname = 'target'
                    tar.addfile(item, None if link else io.BytesIO())
                self.restore(checkpoints, success=False)
                self.assertFalse((self.dest / 'selection-snapshot.json').exists())

    def test_restore_checks_archive_payload_and_does_not_clobber_conflicts(self):
        checkpoints = self.make_archives()
        first = self.dest / 'tive/results/features/000000.npz'
        first.parent.mkdir(parents=True)
        first.write_bytes(b'changed')
        self.assertIn('Existing destination differs', self.restore(checkpoints, success=False).stderr)
        self.assertEqual(first.read_bytes(), b'changed')
        first.unlink()
        manifest = checkpoints / 'selection-state.json'
        obj = json.loads(manifest.read_text())
        obj['files']['tive']['results/features/000000.npz']['sha256'] = '0' * 64
        manifest.write_text(json.dumps(obj))
        self.assertIn('Wrong archive SHA-256', self.restore(checkpoints, success=False).stderr)
        self.assertFalse(first.exists())

    def test_sqlite_with_uncheckpointed_wal_is_not_frozen(self):
        self.file('manifests/catalog.sqlite-wal', b'pending')
        self.freeze(success=False)
        self.assertFalse(self.manifest.exists())


if __name__ == '__main__':
    unittest.main()
