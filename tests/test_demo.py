import io
import hashlib
import math
import json
import pickle
import tempfile
import threading
import unittest
from argparse import Namespace
from contextlib import redirect_stdout
from http.client import HTTPConnection
from pathlib import Path
from unittest.mock import patch

from essay_scoring.__main__ import predict
from essay_scoring.data import Essay
from essay_scoring.demo import BaselineServer
from essay_scoring.models.ridge import fit_ridge


class BaselineDemoTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        cls.run_dir = Path(cls.directory.name) / "ridge"
        cls.run_dir.mkdir()
        cls.record = {"essay_set": 1, "model": "ridge"}
        cls.write_checkpoint()
        checkpoint = cls.run_dir / ('model.pt' if cls.record['model'] == 'han' else 'model.pkl')
        cls.record['checkpoint_verification'] = {'checkpoint_sha256': hashlib.sha256(checkpoint.read_bytes()).hexdigest()}
        (cls.run_dir / 'run.json').write_text(json.dumps(cls.record), encoding='utf-8')
        cls.server = BaselineServer(cls.run_dir, port=0)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def write_checkpoint(cls):
        model = fit_ridge([
            Essay(1, "Computers help students learn and research assignments.", 10),
            Essay(2, "A short answer with few details.", 4),
        ])
        with (cls.run_dir / 'model.pkl').open('wb') as file:
            pickle.dump(model, file)

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=5)
        cls.directory.cleanup()

    def request(self, method, path, body=None, *, headers=None):
        connection = HTTPConnection("127.0.0.1", self.server.server_port, timeout=5)
        try:
            connection.request(method, path, body=body, headers={"Content-Type": "application/json", **(headers or {})})
            response = connection.getresponse()
            return response.status, response.read().decode("utf-8")
        finally:
            connection.close()

    def test_page_and_model_metadata_are_served_together(self):
        status, html = self.request("GET", "/")
        self.assertEqual(status, 200)
        self.assertIn("/api/predict", html)
        self.assertNotIn("mockScore", html)
        status, content = self.request("GET", "/api/model")
        self.assertEqual(status, 200)
        model = json.loads(content)
        self.assertEqual(model["essay_set"], 1)
        self.assertEqual(model["name"], "HAN" if self.record['model'] == 'han' else "TF-IDF + Ridge")
        self.assertEqual(model['model'], self.record['model'])
        self.assertEqual(model['run'], self.run_dir.name)
        self.assertNotIn('mô hình TF-IDF + Ridge', html)
        self.assertIn('model.name', html)
        self.assertIn('model.input_limits', html)
        if self.record['model'] == 'han':
            self.assertEqual(model['input_limits']['max_sentences'], 48)
            self.assertEqual(model['input_limits']['max_words'], 64)
        self.assertEqual(model["score_range"], {"min": 2, "max": 12})

    def test_two_essays_match_cli_predictions(self):
        for index, essay in enumerate([
            "Computers help students learn and find information for assignments.",
            "A short answer.",
        ]):
            with self.subTest(essay=essay):
                status, content = self.request(
                    "POST", "/api/predict", json.dumps({"essay_set": 1, "essay": essay})
                )
                self.assertEqual(status, 200)
                essay_file = self.run_dir / f"essay-{index}.txt"
                essay_file.write_text(essay, encoding="utf-8")
                output = io.StringIO()
                with redirect_stdout(output), patch('essay_scoring.models.han.training_device', return_value=__import__('torch').device('cpu')):
                    predict(Namespace(run_dir=self.run_dir, essay_set=1, essay_file=essay_file))
                api, cli = json.loads(content), json.loads(output.getvalue())
                self.assertTrue(math.isclose(api['predicted_score'], cli['predicted_score'], rel_tol=1e-5, abs_tol=1e-6))
                self.assertEqual(api['rounded_score'], cli['rounded_score'])
                self.assertTrue(2 <= api['predicted_score'] <= 12)

    def test_invalid_inputs_return_clear_errors(self):
        cases = [
            ({"essay_set": 1, "essay": "   "}, "Vui lòng nhập"),
            ({"essay_set": 1, "essay": 123}, "Vui lòng nhập"),
            ({"essay_set": 2, "essay": "An essay."}, "chỉ chấm đề 1"),
            ({"essay_set": True, "essay": "An essay."}, "chỉ chấm đề 1"),
            ([], "mã đề và nội dung"),
        ]
        for payload, message in cases:
            with self.subTest(payload=payload):
                status, content = self.request("POST", "/api/predict", json.dumps(payload))
                self.assertEqual(status, 400)
                self.assertIn(message, json.loads(content)["error"])
        status, content = self.request("POST", "/api/predict", "{broken")
        self.assertEqual(status, 400)
        self.assertIn("JSON", json.loads(content)["error"])

    def test_prediction_failure_returns_json_and_server_recovers(self):
        payload = json.dumps({"essay_set": 1, "essay": "An essay."})
        with patch.object(self.server.model, "predict", side_effect=ValueError("broken model")):
            status, content = self.request("POST", "/api/predict", payload)
        self.assertEqual(status, 500)
        self.assertIn("Vui lòng thử lại", json.loads(content)["error"])
        status, _ = self.request("POST", "/api/predict", payload)
        self.assertEqual(status, 200)

    def test_missing_checkpoint_fails_at_startup(self):
        run_dir = Path(self.directory.name) / "missing-model"
        run_dir.mkdir()
        (run_dir / "run.json").write_text(json.dumps(self.record), encoding="utf-8")
        with self.assertRaises(FileNotFoundError):
            BaselineServer(run_dir, port=0)

    def test_oversized_request_and_wrong_content_type_rejected(self):
        status, content = self.request('POST', '/api/predict', headers={'Content-Length': '1048577'})
        self.assertEqual(status, 400)
        self.assertIn('1 MB', json.loads(content)['error'])
        connection = HTTPConnection('127.0.0.1', self.server.server_port, timeout=5)
        try:
            connection.request('POST', '/api/predict', body='essay', headers={'Content-Type': 'text/plain'})
            self.assertEqual(connection.getresponse().status, 415)
        finally:
            connection.close()

    def test_invalid_artifacts_rejected_before_loading(self):
        with tempfile.TemporaryDirectory() as directory:
            run_dir = Path(directory)
            for metadata in [None, [], {'model': []}, {'model': 'unsupported'},
                             {'model': 'han', 'essay_set': True},
                             {'model': 'ridge', 'essay_set': 1},
                             {'model': 'ridge', 'essay_set': 1, 'checkpoint_verification': {'checkpoint_sha256': '0' * 64}}]:
                with self.subTest(metadata=metadata):
                    (run_dir / 'run.json').write_text(json.dumps(metadata))
                    (run_dir / 'model.pkl').write_bytes(b'not a checkpoint')
                    with patch('essay_scoring.demo.load_ridge') as loader:
                        with self.assertRaises(ValueError):
                            BaselineServer(run_dir, port=0)
                        loader.assert_not_called()


class HANDemoTest(BaselineDemoTest):
    @classmethod
    def write_checkpoint(cls):
        import torch
        from essay_scoring.models.han import HANRegressor
        cls.record['model'] = 'han'
        torch.manual_seed(42)
        model = HANRegressor(5)
        torch.save({'weights': model.state_dict(), 'vocabulary': {'a': 2, 'short': 3, 'essay': 4},
                    'max_sentences': 48, 'max_words': 64, 'score_bounds': [2, 12]}, cls.run_dir / 'model.pt')

    def test_threaded_requests_reuse_one_initialization(self):
        from concurrent.futures import ThreadPoolExecutor
        import torch
        import essay_scoring.models.han as han
        with patch.object(torch, 'load', wraps=torch.load) as load, \
                patch.object(han, 'HANRegressor', wraps=han.HANRegressor) as initialize:
            server = BaselineServer(self.run_dir, port=0)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                identity = id(server.model.model)
                def request(_):
                    conn = HTTPConnection('127.0.0.1', server.server_port, timeout=10)
                    try:
                        conn.request('POST', '/api/predict', json.dumps({'essay_set': 1, 'essay': 'A short essay.'}), {'Content-Type': 'application/json'})
                        response = conn.getresponse()
                        return response.status, json.loads(response.read())
                    finally:
                        conn.close()
                with ThreadPoolExecutor(max_workers=3) as pool:
                    responses = list(pool.map(request, range(6)))
                self.assertTrue(all(status == 200 for status, result in responses))
                self.assertTrue(all(result == responses[0][1] for status, result in responses))
                self.assertEqual(identity, id(server.model.model))
                self.assertEqual(load.call_count, 1)
                self.assertEqual(initialize.call_count, 1)
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=5)
