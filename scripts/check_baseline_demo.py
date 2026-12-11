"""Exercise the real ridge-v2 demo over HTTP without opening test labels.

Run from the repository root after installing requirements-demo.txt and the package.
"""

import hashlib
import io
import json
import math
import platform
import threading
from argparse import Namespace
from contextlib import redirect_stdout
from datetime import datetime, timezone
from http.client import HTTPConnection
from importlib.metadata import version
from pathlib import Path

from essay_scoring.__main__ import predict
from essay_scoring.data import DEFAULT_DATA_PATH, load_training_split, manifest_path
from essay_scoring.demo import BaselineServer
from essay_scoring.metrics import evaluate_scores

run_dir = Path('outputs/set-1/ridge-v2')
record = json.loads((run_dir / 'run.json').read_text(encoding='utf-8'))
checkpoint_hash = hashlib.sha256((run_dir / 'model.pkl').read_bytes()).hexdigest()
assert checkpoint_hash == record['checkpoint_verification']['checkpoint_sha256']
server = BaselineServer(run_dir, port=0)
thread = threading.Thread(target=server.serve_forever, daemon=True)
thread.start()

def request(method, path, payload=None):
    connection = HTTPConnection('127.0.0.1', server.server_port, timeout=10)
    try:
        connection.request(method, path, body=None if payload is None else json.dumps(payload),
                           headers={'Content-Type': 'application/json'})
        response = connection.getresponse()
        return response.status, response.read().decode('utf-8')
    finally:
        connection.close()

try:
    status, html = request('GET', '/')
    assert status == 200 and '/api/predict' in html and 'mockScore' not in html
    status, metadata_text = request('GET', '/api/model')
    metadata = json.loads(metadata_text)
    assert status == 200 and metadata['essay_set'] == 1
    assert metadata['score_range'] == {'min': 2, 'max': 12}
    sample_paths = [Path('demo/examples/essay-set-1.txt'), Path('demo/examples/short-essay-set-1.txt')]
    samples = []
    for path in sample_paths:
        essay = path.read_text(encoding='utf-8').strip()
        status, content = request('POST', '/api/predict', {'essay_set': 1, 'essay': essay})
        assert status == 200
        output = io.StringIO()
        with redirect_stdout(output):
            predict(Namespace(run_dir=run_dir, essay_set=1, essay_file=path))
        api_result = json.loads(content)
        assert api_result == json.loads(output.getvalue())
        samples.append({'essay_file': str(path), 'word_count': len(essay.split()),
                        'response': api_result, 'matches_cli': True})
    errors = []
    for case, payload in [
        ('blank essay', {'essay_set': 1, 'essay': '   '}),
        ('wrong essay set', {'essay_set': 2, 'essay': 'An essay.'}),
    ]:
        status, content = request('POST', '/api/predict', payload)
        assert status == 400 and json.loads(content)['error']
        errors.append({'case': case, 'status': status, 'response': json.loads(content)})

    split, fingerprint = load_training_split(DEFAULT_DATA_PATH, manifest_path(1), 1)
    validation_predictions = []
    for essay in split['validation']:
        status, content = request('POST', '/api/predict', {'essay_set': 1, 'essay': essay.text})
        assert status == 200
        validation_predictions.append(json.loads(content)['predicted_score'])
    metrics = evaluate_scores([essay.score for essay in split['validation']], validation_predictions, (2, 12))
    assert all(math.isclose(metrics[name], record['validation_metrics'][name], rel_tol=1e-10, abs_tol=1e-10)
               for name in metrics)
    report = {
        'status': 'PASS', 'checked_at_utc': datetime.now(timezone.utc).isoformat(),
        'model': metadata, 'checkpoint_sha256': checkpoint_hash,
        'environment': {'python': platform.python_version(), **{name: version(name) for name in
                        ('numpy', 'scikit-learn', 'scipy', 'joblib', 'threadpoolctl')}},
        'http_page_and_metadata': 'PASS', 'samples': samples, 'input_errors': errors,
        'validation_samples_scored_via_http': len(validation_predictions),
        'validation_metrics': metrics, 'matches_published_validation_metrics': True,
        'test_content_and_labels_loaded': False,
        'scope': 'Real-checkpoint HTTP API and CLI; this script does not automate the browser.',
    }
    Path('reports').mkdir(exist_ok=True)
    Path('reports/baseline-demo.json').write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(json.dumps(report, indent=2, ensure_ascii=True))
finally:
    server.shutdown()
    server.server_close()
    thread.join(timeout=5)
