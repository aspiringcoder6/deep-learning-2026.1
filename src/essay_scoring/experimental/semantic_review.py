"""Local-only experimental review demo; never replaces the approved HAN/Ridge API."""
import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import threading

import torch
from essay_scoring.data import SCORE_RANGES
from essay_scoring.models.han import _sentences
from essay_scoring.prompts import PROMPTS
from essay_scoring.experimental.prompt_trait import explain_prediction
from essay_scoring.experimental.residual_traits import ResidualPredictor

ROOT=Path(__file__).resolve().parents[3]
HTML=ROOT/"demo/semantic-review.html"
MAX_REQUEST_BYTES=1_048_576

class ReviewServer(ThreadingHTTPServer):
    daemon_threads=True
    def __init__(self,address,runs_root,bundle,max_spans=30):
        self.runs_root=Path(runs_root);self.bundle=Path(bundle);self.max_spans=max_spans
        for s in SCORE_RANGES:
            if not (self.runs_root/f"set-{s}"/"adapter.pt").is_file():
                raise FileNotFoundError(f"Missing adapter for set {s}")
        self._predictors={};self._lock=threading.RLock()
        super().__init__(address,ReviewHandler)

    def review(self,s,essay):
        with self._lock:
            if s not in self._predictors:
                self._predictors[s]=ResidualPredictor(self.runs_root,self.bundle,s)
            predictor=self._predictors[s]
            result=explain_prediction(predictor,essay,s,self.max_spans)
            limit=predictor.encoder.base.max_sentences
            width=predictor.encoder.base.max_words
            chunks=len(_sentences(essay,10**8,width))
            result["input_diagnostics"].update({"chunks":chunks,"model_max_chunks":limit,"model_max_words":width,
                                                 "truncated":chunks>limit})
            result["model"]="Trait-refined HAN (experimental)"
            lo,hi=SCORE_RANGES[s];result["rubric"]={"min":lo,"max":hi}
            return result

class ReviewHandler(BaseHTTPRequestHandler):
    def _write(self,status,payload,ctype):
        self.send_response(status);self.send_header("Content-Type",ctype)
        self.send_header("Content-Length",str(len(payload)));self.send_header("Cache-Control","no-store")
        self.end_headers();self.wfile.write(payload)
    def _json(self,status,obj):
        self._write(status,json.dumps(obj,ensure_ascii=False,allow_nan=False).encode("utf-8"),"application/json; charset=utf-8")
    def do_GET(self):
        if self.path=="/" or self.path=="/semantic-review.html":
            self._write(200,HTML.read_bytes(),"text/html; charset=utf-8")
        elif self.path=="/api/prompts":
            self._json(200,{"models":"experimental_not_promoted","prompts":[
                {"essay_set":s,"title":PROMPTS[s][0],"summary":PROMPTS[s][1],
                 "source_required":s in (3,4,5,6),"min":SCORE_RANGES[s][0],"max":SCORE_RANGES[s][1]} for s in SCORE_RANGES]})
        elif self.path=="/api/health":
            self._json(200,{"status":"ok","mode":"experimental_review"})
        else:self._json(404,{"error":"Not found"})
    def do_POST(self):
        if self.path!="/api/review":self._json(404,{"error":"Not found"});return
        if self.headers.get_content_type()!="application/json":
            self._json(415,{"error":"Use application/json"});return
        try:
            length=int(self.headers.get("Content-Length","0"))
            if not 0<length<=MAX_REQUEST_BYTES:raise ValueError("Invalid or oversized request")
            payload=json.loads(self.rfile.read(length))
            if not isinstance(payload,dict):raise ValueError("Expected a JSON object")
            s=payload.get("essay_set");essay=payload.get("essay")
            if type(s) is not int or s not in SCORE_RANGES:raise ValueError("Choose one of the eight essay prompts")
            if not isinstance(essay,str) or not essay.strip():raise ValueError("Enter the essay text")
        except (ValueError,TypeError,UnicodeDecodeError) as e:
            self._json(400,{"error":str(e)});return
        try:self._json(200,self.server.review(s,essay))
        except Exception as e:
            self.log_error("Review failed: %s",type(e).__name__)
            self._json(500,{"error":"The experimental model could not complete the review."})

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--runs-root",type=Path,default=Path("outputs/semantic-experiments/residual-seed42-v1"))
    p.add_argument("--bundle",type=Path,default=Path("outputs/application/selected-v1"))
    p.add_argument("--port",type=int,default=8001);p.add_argument("--max-spans",type=int,default=30)
    args=p.parse_args()
    if not 1<=args.max_spans<=60:raise ValueError("max-spans must be between 1 and 60")
    torch.set_num_threads(2)
    with ReviewServer(("127.0.0.1",args.port),args.runs_root,args.bundle,args.max_spans) as server:
        print(f"Experimental semantic review at http://127.0.0.1:{server.server_port}",flush=True)
        try:server.serve_forever()
        except KeyboardInterrupt:pass
if __name__=="__main__":main()
