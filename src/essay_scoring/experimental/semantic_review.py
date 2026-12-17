"""Local-only experimental review demo; never replaces the approved HAN/Ridge API."""
import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import threading
from urllib.parse import parse_qs, urlsplit

import torch
from essay_scoring.data import SCORE_RANGES
from essay_scoring.contextual.source_evidence import SOURCE_SETS
from essay_scoring.models.han import _sentences
from essay_scoring.prompts import PROMPTS
from essay_scoring.experimental.prompt_trait import explain_prediction
from essay_scoring.experimental.reading import DEFAULT_SOURCE_DIR, assigned_reading
from essay_scoring.experimental.residual_traits import ResidualPredictor

ROOT=Path(__file__).resolve().parents[3]
HTML=ROOT/"demo/semantic-review.html"
FOLIO_FILES = {
    "/": ("folio.html", "text/html; charset=utf-8"),
    "/folio.css": ("folio.css", "text/css; charset=utf-8"),
    "/folio.js": ("folio.js", "text/javascript; charset=utf-8"),
    "/folio-diff.js": ("folio-diff.js", "text/javascript; charset=utf-8"),
    "/folio-sample.json": ("folio-sample.json", "application/json; charset=utf-8"),
    "/folio-library.webp": ("folio-library.webp", "image/webp"),
    "/folio-paper.webp": ("folio-paper.webp", "image/webp"),
}
MAX_REQUEST_BYTES=1_048_576

class ReviewServer(ThreadingHTTPServer):
    daemon_threads=True
    def __init__(self,address,runs_root,bundle,max_spans=30,*,source_dir=DEFAULT_SOURCE_DIR,ranker_report=None):
        self.runs_root=Path(runs_root);self.bundle=Path(bundle);self.max_spans=max_spans
        self.source_dir = Path(source_dir)
        self.ranker_report = ranker_report
        self._ranker = None
        self._ranker_lock = threading.Lock()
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

    def experimental_rank(self, essay_set, essay):
        from essay_scoring.experimental.source_ranker import SourceRanker

        with self._ranker_lock:
            if self._ranker is None:
                self._ranker = SourceRanker(ROOT, self.bundle, self.ranker_report)
            return self._ranker.score(essay_set, essay)

class ReviewHandler(BaseHTTPRequestHandler):
    def _write(self,status,payload,ctype):
        self.send_response(status);self.send_header("Content-Type",ctype)
        self.send_header("Content-Length",str(len(payload)));self.send_header("Cache-Control","no-store")
        self.end_headers();self.wfile.write(payload)
    def _json(self,status,obj):
        self._write(status,json.dumps(obj,ensure_ascii=False,allow_nan=False).encode("utf-8"),"application/json; charset=utf-8")
    def do_GET(self):
        url = urlsplit(self.path)
        if url.path in FOLIO_FILES:
            name, content_type = FOLIO_FILES[url.path]
            try:
                payload = (HTML.parent / name).read_bytes()
            except FileNotFoundError:
                self._json(404, {"error": "Not found"})
            else:
                self._write(200, payload, content_type)
        elif self.path=="/semantic-review.html":
            self._write(200,HTML.read_bytes(),"text/html; charset=utf-8")
        elif url.path == "/api/reading":
            try:
                [value] = parse_qs(url.query).get("essay_set", [])
                result = assigned_reading(self.server.source_dir, int(value))
            except ValueError:
                self._json(400, {"error": "Choose a source-based prompt (3–6)."})
            else:
                self._json(200, result)
        elif self.path=="/api/prompts":
            self._json(200,{"models":"experimental_not_promoted",
                "experimental_source_ranker": self.server.ranker_report is not None, "prompts":[
                {"essay_set":s,"title":PROMPTS[s][0],"summary":PROMPTS[s][1],
                 "source_required":s in (3,4,5,6),"min":SCORE_RANGES[s][0],"max":SCORE_RANGES[s][1]} for s in SCORE_RANGES]})
        elif self.path=="/api/health":
            self._json(200,{"status":"ok","mode":"experimental_review"})
        else:self._json(404,{"error":"Not found"})
    def do_POST(self):
        handlers = {
            "/api/review": self.server.review,
            "/api/reading": lambda s, essay: assigned_reading(self.server.source_dir, s, essay),
        }
        if self.server.ranker_report is not None:
            handlers["/api/experimental/source-rank"] = self.server.experimental_rank
        handler = handlers.get(self.path)
        if handler is None:
            self._json(404, {"error": "Not found"})
            return
        if self.headers.get_content_type()!="application/json":
            self._json(415,{"error":"Use application/json"});return
        try:
            length=int(self.headers.get("Content-Length","0"))
            if not 0<length<=MAX_REQUEST_BYTES:raise ValueError("Invalid or oversized request")
            payload=json.loads(self.rfile.read(length))
            if not isinstance(payload,dict):raise ValueError("Expected a JSON object")
            s=payload.get("essay_set");essay=payload.get("essay")
            if type(s) is not int or s not in SCORE_RANGES:raise ValueError("Choose one of the eight essay prompts")
            if self.path != "/api/review" and s not in SOURCE_SETS:
                raise ValueError("Choose a source-based prompt (3–6).")
            if not isinstance(essay,str) or not essay.strip():raise ValueError("Enter the essay text")
        except (ValueError,TypeError,UnicodeDecodeError) as e:
            self._json(400,{"error":str(e)});return
        try:self._json(200,handler(s,essay))
        except Exception as e:
            self.log_error("Review failed: %s",type(e).__name__)
            self._json(500,{"error":"The experimental model could not complete the review."})

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--runs-root",type=Path,default=Path("outputs/semantic-experiments/residual-seed42-v1"))
    p.add_argument("--bundle",type=Path,default=Path("outputs/application/selected-v1"))
    p.add_argument("--port",type=int,default=8001);p.add_argument("--max-spans",type=int,default=30)
    p.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE_DIR,
                   help="Folder containing the local Prompt-3.txt through Prompt-6.txt readings")
    p.add_argument("--experimental-source-ranker", type=Path, metavar="EVALUATION_JSON",
                   help="Enable the separate source ranker experiment in the research view")
    args=p.parse_args()
    if not 1<=args.max_spans<=60:raise ValueError("max-spans must be between 1 and 60")
    torch.set_num_threads(2)
    with ReviewServer(("127.0.0.1",args.port),args.runs_root,args.bundle,args.max_spans,
                      source_dir=args.source_dir, ranker_report=args.experimental_source_ranker) as server:
        print(f"Experimental semantic review at http://127.0.0.1:{server.server_port}",flush=True)
        try:server.serve_forever()
        except KeyboardInterrupt:pass
if __name__=="__main__":main()
