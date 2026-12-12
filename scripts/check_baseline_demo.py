"""Smoke-test a real HAN/Ridge HTTP application using only demo examples.

No dataset access, validation evaluation, benchmarking, or browser automation.
"""

import argparse
import hashlib
import io
import json
import math
import threading
import warnings
from argparse import Namespace
from contextlib import ExitStack, redirect_stdout
from http.client import HTTPConnection
from pathlib import Path
from unittest.mock import patch

from essay_scoring.__main__ import predict
from essay_scoring.demo import BaselineServer


def check(run_dir: Path) -> dict:
    import torch
    import essay_scoring.demo as demo
    import essay_scoring.models.han as han

    record = json.loads((run_dir / 'run.json').read_text(encoding='utf-8'))
    checkpoint = run_dir / ('model.pt' if record['model'] == 'han' else 'model.pkl')
    checkpoint_hash = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    assert checkpoint_hash == record['checkpoint_verification']['checkpoint_sha256']
    tolerance = record['checkpoint_verification']['prediction_tolerance']
    paths = [Path('demo/examples/essay-set-1.txt'), Path('demo/examples/short-essay-set-1.txt')]
    cli_results = []
    # Exercise the existing CLI prediction handler, explicitly using CPU for HAN.
    # Reference initialization is outside the application initialization counters.
    for path in paths:
        output = io.StringIO()
        with redirect_stdout(output), patch.object(han, 'training_device', return_value=torch.device('cpu')):
            predict(Namespace(run_dir=run_dir, essay_set=1, essay_file=path))
        cli_results.append(json.loads(output.getvalue()))

    with ExitStack() as stack:
        load = stack.enter_context(patch.object(torch, 'load', wraps=torch.load))
        initialize = stack.enter_context(patch.object(han, 'HANRegressor', wraps=han.HANRegressor))
        ridge_load = stack.enter_context(patch.object(demo, 'load_ridge', wraps=demo.load_ridge))
        server = BaselineServer(run_dir, port=0)
        model_identity = id(server.model)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()

        def request(method, path, payload=None, *, raw=None, headers=None):
            connection = HTTPConnection('127.0.0.1', server.server_port, timeout=10)
            try:
                body = raw if raw is not None else (None if payload is None else json.dumps(payload))
                connection.request(method, path, body, {'Content-Type': 'application/json', **(headers or {})})
                response = connection.getresponse()
                return response.status, response.read().decode('utf-8')
            finally:
                connection.close()

        try:
            status, html = request('GET', '/')
            assert status == 200 and '/api/predict' in html and 'mockScore' not in html
            assert 'mô hình TF-IDF + Ridge' not in html
            status, content = request('GET', '/api/model')
            metadata = json.loads(content)
            assert status == 200 and metadata['model'] == record['model']
            assert metadata['essay_set'] == 1 and metadata['run'] == run_dir.name
            assert metadata['score_range'] == {'min': 2, 'max': 12}
            if record['model'] == 'han':
                assert metadata['name'] == 'HAN' and metadata['input_limits']['max_sentences'] == 48
                assert metadata['input_limits']['max_words'] == 64
            samples = []
            for path, cli in zip(paths, cli_results, strict=True):
                essay = path.read_text(encoding='utf-8').strip()
                payload = {'essay_set': 1, 'essay': essay}
                status, content = request('POST', '/api/predict', payload)
                api = json.loads(content)
                assert status == 200 and math.isfinite(api['predicted_score']) and 2 <= api['predicted_score'] <= 12
                difference = abs(api['predicted_score'] - cli['predicted_score'])
                assert math.isclose(api['predicted_score'], cli['predicted_score'], rel_tol=tolerance['relative'], abs_tol=tolerance['absolute'])
                assert api['rounded_score'] == cli['rounded_score']
                for _ in range(2):
                    repeated_status, repeated = request('POST', '/api/predict', payload)
                    assert repeated_status == 200 and json.loads(repeated) == api
                samples.append({'essay_file': str(path), 'api': api, 'cli_cpu': cli,
                                'absolute_score_difference': difference, 'rounded_scores_identical': True,
                                'repeat_requests': 2, 'repeat_results_identical': True})
            errors = []
            for case, payload in [
                ('blank essay', {'essay_set': 1, 'essay': '   '}),
                ('invalid essay', {'essay_set': 1, 'essay': 123}),
                ('wrong essay set', {'essay_set': 2, 'essay': 'An essay.'}),
            ]:
                status, content = request('POST', '/api/predict', payload)
                assert status == 400 and json.loads(content)['error']
                errors.append({'case': case, 'status': status, 'response': json.loads(content)})
            for case, body in [('malformed JSON', '{broken'), ('oversized request', None)]:
                status, content = request('POST', '/api/predict', raw=body, headers={'Content-Length': '1048577'} if case == 'oversized request' else None)
                assert status == 400 and json.loads(content)['error']
                errors.append({'case': case, 'status': status, 'response': json.loads(content)})
            counts = {'torch_load': load.call_count, 'han_model_initialization': initialize.call_count,
                      'ridge_load': ridge_load.call_count}
            assert counts == ({'torch_load': 1, 'han_model_initialization': 1, 'ridge_load': 0}
                              if record['model'] == 'han' else
                              {'torch_load': 0, 'han_model_initialization': 0, 'ridge_load': 1})
            assert model_identity == id(server.model)
            result = {'status': 'PASS', 'model': metadata, 'checkpoint_sha256': checkpoint_hash,
                      'device': 'cpu', 'http_page_and_metadata': 'PASS', 'samples': samples,
                      'input_errors': errors, 'initialization_counts': counts,
                      'same_model_instance_after_requests': True, 'successful_prediction_requests': 6,
                      'tolerance': tolerance, 'validation_evaluation': False,
                      'test_content_and_labels_loaded': False, 'browser_interaction_tested': False,
                      'reference': 'existing CLI predict handler with HAN CPU device selection'}
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)
        result['server_shutdown'] = not thread.is_alive()
        assert result['server_shutdown']
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, default=Path('outputs/set-1/han-v2'))
    parser.add_argument('--report', type=Path, default=Path('reports/demo-smoke.json'))
    args = parser.parse_args()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        result = check(args.run_dir)
    result['warnings'] = [{'category': w.category.__name__, 'message': str(w.message)} for w in caught]
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(result, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(json.dumps(result, indent=2, ensure_ascii=True))


if __name__ == '__main__':
    main()
