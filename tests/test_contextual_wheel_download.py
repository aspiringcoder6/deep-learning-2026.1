"""Offline wheel-downloader tests. No real model downloads or package installation."""
import hashlib
import importlib.util
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch


MODULE_PATH = Path(__file__).resolve().parents[1] / 'scripts' / 'download_contextual_torch.py'
MODULE_SPEC = importlib.util.spec_from_file_location('download_contextual_torch', MODULE_PATH)
dl = importlib.util.module_from_spec(MODULE_SPEC)
MODULE_SPEC.loader.exec_module(dl)
NAME = 'torch-2.11.0+cu126-cp312-cp312-win_amd64.whl'
TAG = 'cp312-cp312-win_amd64'
URL = 'https://download-r2.pytorch.org/whl/cu126/torch-2.11.0%2Bcu126-cp312-cp312-win_amd64.whl'


def dummy_wheel(path):
    with zipfile.ZipFile(path, 'w') as z:
        z.writestr('torch-2.11.0+cu126.dist-info/METADATA', 'Name: torch\nVersion: 2.11.0+cu126\n')
        z.writestr('torch-2.11.0+cu126.dist-info/WHEEL', f'Wheel-Version: 1.0\nTag: {TAG}\n')
        z.writestr('torch/lib/torch_cuda.dll', b'fixture-only-not-a-real-dll')


class WheelDownloadTests(unittest.TestCase):
    def test_index_matching_and_hash_required(self):
        digest = 'a' * 64
        html = f'<a href="{URL}#sha256={digest}">wheel</a>'
        self.assertEqual(dl.parse_spec(html, NAME), {'filename': NAME, 'sha256': digest, 'url': URL})
        with self.assertRaises(RuntimeError):
            dl.parse_spec(f'<a href="{URL}">unhashed</a>', NAME)
        with self.assertRaises(RuntimeError):
            dl.parse_spec(html.replace('download-r2.pytorch.org', 'example.com'), NAME)

    def test_resume_partial_then_reuse_verified_wheel(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fixture = root / 'fixture.zip'
            dummy_wheel(fixture)
            full = fixture.read_bytes()
            digest = hashlib.sha256(full).hexdigest()
            spec = {'filename': NAME, 'sha256': digest, 'url': URL}
            wheel = root / NAME
            part = wheel.with_suffix('.whl.part')
            part.write_bytes(full[:len(full)//2])

            def fake_curl(command):
                self.assertIn('--continue-at', command)
                self.assertEqual(Path(command[command.index('--output')+1]), part)
                with part.open('ab') as f:
                    f.write(full[part.stat().st_size:])
                return type('Result', (), {'returncode': 0})()

            with patch.object(dl, 'wheel_name', return_value=NAME), patch.object(dl, 'fetch_spec', return_value=spec), \
                    patch.object(dl.shutil, 'which', return_value='fake-curl'), patch.object(dl.subprocess, 'run', side_effect=fake_curl):
                self.assertEqual(dl.download_wheel(root), wheel)
            self.assertEqual(wheel.read_bytes(), full)
            self.assertFalse(part.exists())
            sidecar = wheel.with_suffix('.whl.verified.json')
            self.assertEqual(json.loads(sidecar.read_text())['sha256'], digest)
            with patch.object(dl, 'wheel_name', return_value=NAME), patch.object(dl, 'fetch_spec', side_effect=AssertionError('network')), \
                    patch.object(dl.subprocess, 'run', side_effect=AssertionError('download')):
                self.assertEqual(dl.download_wheel(root), wheel)

    def test_existing_corrupt_wheel_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            wheel = root / NAME
            wheel.write_bytes(b'bad-wheel')
            spec = {'filename': NAME, 'sha256': 'b'*64, 'url': URL}
            with patch.object(dl, 'wheel_name', return_value=NAME), patch.object(dl, 'fetch_spec', return_value=spec), \
                    patch.object(dl.shutil, 'which', return_value='fake-curl'):
                with self.assertRaises(ValueError):
                    dl.download_wheel(root)
            self.assertEqual(wheel.read_bytes(), b'bad-wheel')

    def test_retry_transient_lock(self):
        attempts = []
        def operation():
            attempts.append(True)
            if len(attempts) < 3:
                raise PermissionError('temporary file lock')
            return 7
        with patch.object(dl.time, 'sleep'):
            self.assertEqual(dl.retry_locked(operation), 7)
        self.assertEqual(len(attempts), 3)


if __name__ == '__main__':
    unittest.main()
