import csv
import hashlib
import io
import json
import tempfile
import unittest
from argparse import Namespace
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from essay_scoring.__main__ import evaluate, finalize
from essay_scoring.artifacts import text_sha256
from essay_scoring.data import create_manifest


class TestHoldoutGate(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.data = self.root / 'essays.tsv'
        with self.data.open('w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f, delimiter='\t')
            writer.writerow(['essay_id', 'essay_set', 'essay', 'domain1_score'])
            for i in range(20):
                writer.writerow([i, 1, f'Synthetic essay number {i}.', 8])
        self.manifest, _ = create_manifest(self.data, 1, 42)
        self.manifest_file = self.root / 'split.json'
        self.manifest_file.write_text(json.dumps(self.manifest, indent=2) + '\n')
        self.runs = {}
        for model in ('ridge', 'han'):
            run = self.root / model
            run.mkdir()
            (run / ('model.pkl' if model == 'ridge' else 'model.pt')).write_bytes(b'synthetic checkpoint')
            record = {
                'essay_set': 1, 'model': model, 'split_version': 1, 'seed': 42,
                'validation_metrics': {'qwk': None, 'mse': 0.0},
                'dataset_sha256': self.manifest['dataset_sha256'],
                'manifest_sha256': text_sha256(self.manifest_file),
                'splits': self.manifest['splits'],
            }
            (run / 'run.json').write_text(json.dumps(record, indent=2) + '\n')
            self.runs[model] = run
        self.selection_file = self.root / 'final-selection.json'

    def finalize(self, model):
        with redirect_stdout(io.StringIO()):
            finalize(Namespace(run_dir=self.runs[model], manifest=self.manifest_file,
                               note='Selected using synthetic validation.'))

    def lock_both(self):
        for model in self.runs:
            self.finalize(model)

    def args(self, model='ridge', final_model=True):
        return Namespace(run_dir=self.runs[model], final_model=final_model,
                         data=self.data, manifest=self.manifest_file)

    def assert_rejected_before_loading(self, args=None, pattern=None):
        with patch('essay_scoring.__main__.load_asap') as loader, \
                patch('essay_scoring.__main__.read_manifest') as manifest_loader, \
                patch('essay_scoring.__main__._predict') as predictor:
            with self.assertRaisesRegex((ValueError, OSError), pattern or '.'):
                evaluate(args or self.args())
            loader.assert_not_called()
            manifest_loader.assert_not_called()
            predictor.assert_not_called()

    def test_evaluation_rejected_before_finalization(self):
        self.assert_rejected_before_loading(self.args(final_model=False), 'sealed')
        self.assert_rejected_before_loading(pattern='sealed')

    def test_evaluation_rejected_with_only_one_model(self):
        self.finalize('ridge')
        self.assert_rejected_before_loading(pattern='both')
        self.assert_rejected_before_loading(self.args('han'), 'both')

    def test_both_models_authorized_and_finalization_idempotent(self):
        self.lock_both()
        before = self.selection_file.read_bytes()
        timestamp = self.selection_file.stat().st_mtime_ns
        state = json.loads(before)
        self.assertEqual(set(state['selections']), {'ridge', 'han'})
        for model in self.runs:
            with self.subTest(model=model):
                self.finalize(model)
                self.assertEqual(before, self.selection_file.read_bytes())
                self.assertEqual(timestamp, self.selection_file.stat().st_mtime_ns)
                with patch('essay_scoring.__main__._predict', return_value=[8.0, 8.0]) as predictor:
                    output = io.StringIO()
                    with redirect_stdout(output):
                        evaluate(self.args(model))
                    self.assertEqual(json.loads(output.getvalue())['test_metrics']['mse'], 0.0)
                    predictor.assert_called_once()

    def test_replacing_finalized_model_or_reason_rejected(self):
        self.lock_both()
        before = self.selection_file.read_bytes()
        substitute = self.root / 'ridge-substitute'
        substitute.mkdir()
        for p in self.runs['ridge'].iterdir():
            (substitute / p.name).write_bytes(p.read_bytes())
        args = self.args()
        args.run_dir = substitute
        self.assert_rejected_before_loading(args, 'not finalized')
        with self.assertRaisesRegex(ValueError, 'different final'):
            finalize(Namespace(run_dir=substitute, manifest=self.manifest_file,
                               note='Selected using synthetic validation.'))
        with self.assertRaises(ValueError):
            finalize(Namespace(run_dir=self.runs['ridge'], manifest=self.manifest_file, note='Changed reason'))
        self.assertEqual(before, self.selection_file.read_bytes())

    def test_changed_checkpoint_or_run_metadata_of_either_model_rejected(self):
        self.lock_both()
        for model in self.runs:
            for filename in ('run.json', 'model.pkl' if model == 'ridge' else 'model.pt'):
                p = self.runs[model] / filename
                before = p.read_bytes()
                with self.subTest(model=model, filename=filename):
                    p.write_bytes(before + (b' ' if filename == 'run.json' else b'changed'))
                    self.assert_rejected_before_loading()
                    with self.assertRaises(ValueError):
                        self.finalize(model)
                p.write_bytes(before)

    def test_changed_data_manifest_or_split_ids_rejected_before_loading(self):
        self.lock_both()
        for p in (self.data, self.manifest_file):
            before = p.read_bytes()
            with self.subTest(path=p.name):
                p.write_bytes(before + b' ')
                self.assert_rejected_before_loading()
            p.write_bytes(before)
        # Even a manifest whose checksum was updated in the lock cannot
        # silently replace the split IDs still bound by the run metadata.
        changed = json.loads(self.manifest_file.read_text())
        changed['splits']['test'].reverse()
        self.manifest_file.write_text(json.dumps(changed))
        self.assert_rejected_before_loading()

    def test_second_model_must_share_dataset_and_manifest(self):
        self.finalize('ridge')
        before = self.selection_file.read_bytes()
        p = self.runs['han'] / 'run.json'
        original = p.read_bytes()
        for field, value in (('dataset_sha256', '0' * 64), ('manifest_sha256', '0' * 64),
                             ('essay_set', 2), ('split_version', 2)):
            with self.subTest(field=field):
                record = json.loads(original)
                record[field] = value
                p.write_text(json.dumps(record))
                with self.assertRaises(ValueError):
                    self.finalize('han')
                self.assertEqual(before, self.selection_file.read_bytes())
        p.write_bytes(original)

    def test_invalid_or_incomplete_state_fails_closed(self):
        self.lock_both()
        original = self.selection_file.read_bytes()
        state = json.loads(original)
        variants = [None, {}, {'schema_version': 2},
                    {**state, 'selections': {}},
                    {**state, 'selections': {'ridge': {}}},
                    {**state, 'selections': {'unknown': state['selections']['ridge']}},
                    {**state, 'dataset_sha256': '0' * 64}]
        for change in ('missing_note', 'wrong_model', 'path_traversal', 'missing_checkpoint_hash'):
            bad = json.loads(original)
            entry = bad['selections']['ridge']
            if change == 'missing_note': del entry['selection_note']
            if change == 'wrong_model': entry['model'] = 'han'
            if change == 'path_traversal': entry['run_directory'] = '../ridge'
            if change == 'missing_checkpoint_hash': del entry['model_sha256']
            variants.append(bad)
        for index, state in enumerate(variants):
            with self.subTest(index=index):
                self.selection_file.write_text(json.dumps(state))
                self.assert_rejected_before_loading()
                before = self.selection_file.read_bytes()
                with self.assertRaises((ValueError, OSError)):
                    self.finalize('ridge')
                self.assertEqual(before, self.selection_file.read_bytes())
        self.selection_file.write_text('{')
        self.assert_rejected_before_loading()

    def test_checkpoint_must_match_recorded_run_checksum(self):
        p = self.runs['ridge'] / 'run.json'
        record = json.loads(p.read_text())
        record['checkpoint_verification'] = {'checkpoint_sha256': '0' * 64}
        p.write_text(json.dumps(record))
        with self.assertRaisesRegex(ValueError, 'Checkpoint differs'):
            self.finalize('ridge')
        self.assertFalse(self.selection_file.exists())

    def test_legacy_selection_rejected_without_overwriting(self):
        legacy = {'essay_set': 1, 'model': 'ridge', 'run_sha256': text_sha256(self.runs['ridge'] / 'run.json')}
        self.selection_file.write_text(json.dumps(legacy))
        before = self.selection_file.read_bytes()
        self.assert_rejected_before_loading(pattern='Legacy')
        with self.assertRaisesRegex(ValueError, 'Legacy'):
            self.finalize('ridge')
        self.assertEqual(before, self.selection_file.read_bytes())

    def test_legacy_run_and_manifest_hashes_survive_windows_line_endings(self):
        # Run metadata may reference the historical CRLF manifest hash.
        manifest_bytes = self.manifest_file.read_bytes().replace(b'\r\n', b'\n').replace(b'\n', b'\r\n')
        self.manifest_file.write_bytes(manifest_bytes)
        for run in self.runs.values():
            p = run / 'run.json'
            record = json.loads(p.read_text())
            record['manifest_sha256'] = hashlib.sha256(manifest_bytes).hexdigest()
            p.write_bytes((json.dumps(record, indent=2) + '\n').encode().replace(b'\n', b'\r\n'))
        self.lock_both()
        state = json.loads(self.selection_file.read_text())
        state['manifest_sha256'] = hashlib.sha256(manifest_bytes).hexdigest()
        for entry in state['selections'].values():
            entry['manifest_sha256'] = state['manifest_sha256']
        for model, run in self.runs.items():
            p = run / 'run.json'
            state['selections'][model]['run_sha256'] = hashlib.sha256(p.read_bytes()).hexdigest()
            p.write_bytes(p.read_bytes().replace(b'\r\n', b'\n'))
        self.selection_file.write_text(json.dumps(state))
        before = self.selection_file.read_bytes()
        self.manifest_file.write_bytes(manifest_bytes.replace(b'\r\n', b'\n'))
        for model in self.runs:
            with patch('essay_scoring.__main__._predict', return_value=[8.0, 8.0]):
                with redirect_stdout(io.StringIO()):
                    evaluate(self.args(model))
            self.finalize(model)
        self.assertEqual(before, self.selection_file.read_bytes())

    def test_saved_results_use_one_prediction_pass_and_scoring_conventions(self):
        from essay_scoring.metrics import evaluate_scores
        self.lock_both()
        for model in self.runs:
            with self.subTest(model=model):
                args = self.args(model)
                args.output = self.root / (model + '-results.json')
                args.device = 'cpu'
                # Include clipping and a half-up tie; actual synthetic scores are 8.
                with patch('essay_scoring.__main__._predict', return_value=[1.0, 8.5]) as predictor:
                    output = io.StringIO()
                    with redirect_stdout(output):
                        evaluate(args)
                    predictor.assert_called_once()
                    self.assertEqual(predictor.call_args.kwargs, {'device': 'cpu'})
                saved = json.loads(args.output.read_text())
                expected = evaluate_scores([8, 8], [2.0, 8.5], (2, 12))
                self.assertEqual(saved['test_metrics'], expected)
                self.assertEqual(json.loads(output.getvalue()), {
                    'essay_set': 1, 'model': model, 'test_metrics': expected})
                rows = saved['predictions']
                self.assertEqual([r['essay_id'] for r in rows], self.manifest['splits']['test'])
                self.assertEqual([r['predicted_score'] for r in rows], [2.0, 8.5])
                self.assertEqual([r['rounded_score'] for r in rows], [2, 9])
                self.assertEqual(saved['test_sample_count'], 2)
                self.assertEqual(saved['inference_device'], 'cpu')
                for key, path in [('dataset', self.data), ('manifest', self.manifest_file),
                                  ('checkpoint', self.runs[model] / ('model.pkl' if model == 'ridge' else 'model.pt')),
                                  ('run_metadata', self.runs[model] / 'run.json'),
                                  ('final_selection', self.selection_file)]:
                    self.assertEqual(saved['artifact_sha256'][key], hashlib.sha256(path.read_bytes()).hexdigest())
                before = args.output.read_bytes()
                self.assert_rejected_before_loading(args, 'overwrite')
                self.assertEqual(before, args.output.read_bytes())

    def test_output_option_does_not_bypass_finalization(self):
        args = self.args()
        args.output = self.root / 'results.json'
        args.device = 'cpu'
        self.assert_rejected_before_loading(args, 'sealed')
        self.finalize('ridge')
        self.assert_rejected_before_loading(args, 'both')
        self.finalize('han')
        self.selection_file.write_text('{}')
        self.assert_rejected_before_loading(args, 'Legacy')
        self.assertFalse(args.output.exists())

    def test_saved_output_rejects_nonfinite_or_wrong_length_predictions(self):
        self.lock_both()
        args = self.args()
        args.output = self.root / 'results.json'
        for predictions in ([float('nan'), 8.0], [8.0]):
            with self.subTest(predictions=predictions):
                with patch('essay_scoring.__main__._predict', return_value=predictions) as predictor:
                    with self.assertRaises(ValueError):
                        evaluate(args)
                    predictor.assert_called_once()
                self.assertFalse(args.output.exists())

    def test_explicit_cpu_prediction_dispatch_loads_han_once(self):
        import essay_scoring.models.han as han
        from essay_scoring.__main__ import _predict
        with patch.object(han.HANPredictor, 'from_path') as load:
            load.return_value.predict.return_value = [8.0, 9.0]
            self.assertEqual(_predict(self.runs['han'], {'model': 'han', 'essay_set': 1},
                                      ['Synthetic one.', 'Synthetic two.'], device='cpu'), [8.0, 9.0])
            load.assert_called_once_with(self.runs['han'] / 'model.pt', (2, 12), device='cpu')
            load.return_value.predict.assert_called_once_with(['Synthetic one.', 'Synthetic two.'])


if __name__ == '__main__':
    unittest.main()
