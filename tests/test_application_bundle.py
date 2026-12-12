"""Selection identity checks and end-to-end inference for the integrated 16-model bundle."""
import hashlib
import json
import tempfile
import threading
import unittest
from http.client import HTTPConnection
from pathlib import Path

import torch
from essay_scoring.__main__ import _selection_entry,_read_selection
from essay_scoring.artifacts import text_sha256
from essay_scoring.data import SCORE_RANGES,load_training_split
from essay_scoring.demo import BaselineServer,DEFAULT_RUNS_ROOT
from essay_scoring.models.han import HANPredictor
from essay_scoring.models.ridge import load_ridge
from essay_scoring.metrics import clip_scores


class SeedIdentityTest(unittest.TestCase):
    def test_explicit_split_seed_allows_independent_training_seed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);run_dir=root/'han';run_dir.mkdir();manifest=root/'manifest.json'
            state={'version':1,'essay_set':1,'seed':42,'dataset_sha256':'a'*64,'splits':{'train':[1],'validation':[2],'test':[3]}}
            manifest.write_text(json.dumps(state));(run_dir/'model.pt').write_bytes(b'never deserialized')
            run={'model':'han','essay_set':1,'split_version':1,'seed':43,'split_seed':42,'dataset_sha256':state['dataset_sha256'],
                 'manifest_sha256':text_sha256(manifest),'splits':state['splits'],'validation_metrics':{'mse':1.,'qwk':.5}}
            file=run_dir/'run.json';file.write_text(json.dumps(run))
            self.assertEqual(_selection_entry(run_dir,manifest)['model'],'han')
            del run['split_seed'];file.write_text(json.dumps(run))
            with self.assertRaises(ValueError):_selection_entry(run_dir,manifest)
            run['split_seed']=41;file.write_text(json.dumps(run))
            with self.assertRaises(ValueError):_selection_entry(run_dir,manifest)
            run['split_seed']=42;run['seed']=True;file.write_text(json.dumps(run))
            with self.assertRaises(ValueError):_selection_entry(run_dir,manifest)


@unittest.skipUnless((DEFAULT_RUNS_ROOT/'application-models.json').is_file(),'Prepared application bundle required')
class ApplicationBundleTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.bundle=json.loads((DEFAULT_RUNS_ROOT/'application-models.json').read_text())
        cls.server=BaselineServer(port=0,runs_root=DEFAULT_RUNS_ROOT)
        cls.thread=threading.Thread(target=cls.server.serve_forever,daemon=True);cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown();cls.server.server_close();cls.thread.join(timeout=5)

    def request(self,method,path,payload=None):
        conn=HTTPConnection('127.0.0.1',self.server.server_port,timeout=15)
        try:
            conn.request(method,path,json.dumps(payload) if payload else None,{'Content-Type':'application/json'})
            res=conn.getresponse();return res.status,json.loads(res.read())
        finally:conn.close()

    def test_all_sixteen_choices_match_loaded_checkpoint_and_rubric(self):
        status,catalog=self.request('GET','/api/models');self.assertEqual(status,200);self.assertEqual(len(catalog['models']),16)
        self.assertEqual(catalog['default'],{'essay_set':1,'model':'han'})
        for s in range(1,9):
            state=_read_selection(DEFAULT_RUNS_ROOT/f'set-{s}/final-selection.json',Path(f'data/splits/set-{s}-v1.json'))
            essay=load_training_split(Path('data/raw/training_set_rel3.tsv'),Path(f'data/splits/set-{s}-v1.json'),s)[0]['validation'][0].text
            for model in ('han','ridge'):
                path=DEFAULT_RUNS_ROOT/f'set-{s}'/state['selections'][model]['run_directory']
                predictor=HANPredictor.from_path(path/'model.pt',SCORE_RANGES[s],device='cpu') if model=='han' else load_ridge(path/'model.pkl')
                expected=clip_scores(predictor.predict([essay]),SCORE_RANGES[s])[0]
                status,result=self.request('POST','/api/predict',{'essay_set':s,'model':model,'essay':essay})
                self.assertEqual(status,200);self.assertAlmostEqual(result['predicted_score'],expected,places=5)
                lo,hi=SCORE_RANGES[s];self.assertTrue(lo<=result['predicted_score']<=hi)
                status,info=self.request('GET',f'/api/model?essay_set={s}&model={model}')
                self.assertEqual(status,200);self.assertIn('configuration',info)
                run=json.loads((path/'run.json').read_text());self.assertEqual(info['training_seed'],run['seed'])
                if model=='han':
                    self.assertEqual(predictor.model.embedding.embedding_dim,100)
                    self.assertEqual(info['split_seed'],42)
                else:
                    self.assertEqual(info['configuration']['length_feature'],s in (1,3,5))
        self.assertEqual(len(self.server._contexts),16)

    def test_invalid_choices_still_rejected(self):
        for payload in ({'essay_set':9,'model':'han','essay':'x'}, {'essay_set':True,'model':'ridge','essay':'x'}, {'essay_set':1,'model':'bad','essay':'x'}):
            self.assertEqual(self.request('POST','/api/predict',payload)[0],400)


if __name__=='__main__':unittest.main()
