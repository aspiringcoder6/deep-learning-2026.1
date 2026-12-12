import hashlib
import io
import json
from pathlib import Path
import tempfile
import threading
import unittest
from argparse import Namespace
from contextlib import redirect_stdout
from http.client import HTTPConnection
from unittest.mock import patch

from essay_scoring.__main__ import finalize
from essay_scoring.artifacts import text_sha256
from essay_scoring.data import SCORE_RANGES
from essay_scoring.demo import BaselineServer


class StubPredictor:
    max_sentences = 48
    max_words = 64

    def __init__(self, bounds):
        self.bounds = bounds

    def predict(self, texts):
        return [sum(self.bounds) / 2 for _ in texts]


class MultiSetDemoTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.manifests = self.root / 'manifests'
        self.manifests.mkdir()
        for s in range(1, 9):
            parent = self.root / f'set-{s}'
            parent.mkdir()
            manifest = {'version': 1, 'essay_set': s, 'seed': 42, 'dataset_sha256': 'a' * 64,
                        'splits': {'train': [s * 10], 'validation': [s * 10 + 1], 'test': [s * 10 + 2]}}
            path = self.manifests / f'set-{s}-v1.json'
            path.write_text(json.dumps(manifest))
            for model in ('ridge', 'han'):
                run_dir = parent / model
                run_dir.mkdir()
                checkpoint = run_dir / ('model.pt' if model == 'han' else 'model.pkl')
                checkpoint.write_bytes(b'synthetic checkpoint, never deserialized')
                run = {'model': model, 'essay_set': s, 'seed': 42, 'split_version': 1,
                       'dataset_sha256': manifest['dataset_sha256'], 'manifest_sha256': text_sha256(path),
                       'splits': manifest['splits'], 'validation_metrics': {'qwk': 0.5, 'mse': 1.0},
                       'checkpoint_verification': {'checkpoint_sha256': hashlib.sha256(checkpoint.read_bytes()).hexdigest()}}
                (run_dir / 'run.json').write_text(json.dumps(run))
                with redirect_stdout(io.StringIO()):
                    finalize(Namespace(run_dir=run_dir, manifest=path, note='Synthetic validation selection'))
        self.ridge_loader = self.enterContext(patch('essay_scoring.demo.load_ridge', side_effect=lambda p: StubPredictor(SCORE_RANGES[int(p.parents[1].name.split('-')[1])])) )
        self.han_loader = self.enterContext(patch('essay_scoring.models.han.HANPredictor.from_path', side_effect=lambda p,bounds,device: StubPredictor(bounds)))
        self.server = BaselineServer(port=0, runs_root=self.root, manifest_dir=self.manifests)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.addCleanup(self.stop)

    def stop(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)

    def request(self, method, path, payload=None):
        conn = HTTPConnection('127.0.0.1', self.server.server_port, timeout=5)
        try:
            body = json.dumps(payload) if payload is not None else None
            conn.request(method, path, body, {'Content-Type': 'application/json'})
            response = conn.getresponse()
            return response.status, json.loads(response.read())
        finally:
            conn.close()

    def test_catalog_and_each_prompt_range(self):
        status, catalog = self.request('GET', '/api/models')
        self.assertEqual(status, 200)
        self.assertEqual(len(catalog['models']), 16)
        self.assertEqual(catalog['default'], {'essay_set': 1, 'model': 'han'})
        self.assertEqual(self.han_loader.call_count, 1)
        for s in range(1, 9):
            for model in ('han', 'ridge'):
                status, info = self.request('GET', f'/api/model?essay_set={s}&model={model}')
                self.assertEqual(status, 200)
                self.assertEqual(info['essay_set'], s)
                lo, hi = SCORE_RANGES[s]
                self.assertEqual(info['score_range'], {'min': lo, 'max': hi})
                self.assertEqual(info['prompt']['source_required'], s in (3, 4, 5, 6))
                self.assertTrue(info['prompt']['summary'])

    def test_all_choices_reuse_one_cached_predictor_each(self):
        for repeat in range(2):
            for s in range(1, 9):
                for model in ('ridge', 'han'):
                    status, result = self.request('POST', '/api/predict', {'essay_set': s, 'model': model, 'essay': 'Synthetic essay.'})
                    self.assertEqual(status, 200)
                    self.assertEqual(result['essay_set'], s)
                    self.assertEqual(result['model'], model)
                    self.assertEqual(result['predicted_score'], sum(SCORE_RANGES[s]) / 2)
        self.assertEqual(self.han_loader.call_count, 8)
        self.assertEqual(self.ridge_loader.call_count, 8)
        self.assertEqual(len(self.server._contexts), 16)

    def test_invalid_choice_rejected_without_loading(self):
        for payload in [{'essay_set': 9, 'model': 'han'}, {'essay_set': True}, {'essay_set': 2, 'model': []}, {'essay_set': 2, 'model': 'unknown'}, {'essay_set': 2, 'essay': ''}]:
            payload.setdefault('essay', 'Synthetic essay.')
            status, result = self.request('POST', '/api/predict', payload)
            self.assertEqual(status, 400)
            self.assertIn('error', result)
        self.assertEqual(self.han_loader.call_count, 1)
        self.assertEqual(self.ridge_loader.call_count, 0)

    def test_examples_are_explicitly_illustrative_and_no_path_traversal(self):
        for s in range(1, 9):
            status, example = self.request('GET', f'/api/example?essay_set={s}')
            self.assertEqual(status, 200)
            self.assertTrue(example['essay'])
            self.assertIn('tự soạn', example['description'])
        status, _ = self.request('GET', '/api/example?essay_set=../../data/raw')
        self.assertEqual(status, 400)

    def test_tampered_lazy_checkpoint_fails_before_deserialization(self):
        (self.root / 'set-8/han/model.pt').write_bytes(b'changed')
        status, _ = self.request('POST', '/api/predict', {'essay_set': 8, 'model': 'han', 'essay': 'Synthetic.'})
        self.assertEqual(status, 500)
        self.assertEqual(self.han_loader.call_count, 1)

    def test_partial_registry_fails_closed(self):
        (self.root / 'set-8/final-selection.json').unlink()
        with self.assertRaises(FileNotFoundError):
            BaselineServer(port=0, runs_root=self.root, manifest_dir=self.manifests)
