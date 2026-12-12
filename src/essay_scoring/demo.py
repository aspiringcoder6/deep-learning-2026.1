"""Serve the local essay-scoring interface with a trained HAN or Ridge model."""

import argparse
import json
import hashlib
import threading
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit, parse_qs

from essay_scoring.__main__ import _read_run, _read_selection, prediction_result
from essay_scoring.data import SCORE_RANGES
from essay_scoring.models.ridge import load_ridge
from essay_scoring.prompts import prompt_info

MAX_REQUEST_BYTES = 1_048_576


DEFAULT_RUNS_ROOT = Path("outputs/application/selected-v1")
LEGACY_RUNS_ROOT = Path("outputs/all-sets/mps-v1")


def _run_metadata(run_dir):
    run = _read_run(run_dir)
    if not isinstance(run, dict) or run.get("model") not in ("ridge", "han"):
        raise ValueError("Demo cần một run HAN hoặc TF-IDF + Ridge.")
    essay_set = run.get("essay_set")
    if type(essay_set) is not int or essay_set not in SCORE_RANGES:
        raise ValueError("Mã đề trong run.json không hợp lệ.")
    checkpoint = run_dir / ("model.pkl" if run["model"] == "ridge" else "model.pt")
    verification = run.get("checkpoint_verification")
    expected = verification.get("checkpoint_sha256") if isinstance(verification, dict) else None
    if not isinstance(expected, str) or len(expected) != 64:
        raise ValueError("run.json cần checkpoint_sha256 hợp lệ trước khi nạp mô hình.")
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != expected:
        raise ValueError("Checksum checkpoint không khớp run.json.")
    low, high = SCORE_RANGES[essay_set]
    info = {"model": run["model"], "name": "HAN" if run["model"] == "han" else "TF-IDF + Ridge",
            "run": run_dir.name, "essay_set": essay_set,
            "score_range": {"min": low, "max": high}, "prompt": prompt_info(essay_set)}
    if "application_selection" in run:
        info["configuration"] = run["model_settings"]
        info["validation_metrics"] = run["validation_metrics"]
        info["training_seed"] = run["seed"]
        info["split_seed"] = run.get("split_seed", run["seed"])
    if run["model"] == "han":
        settings = run.get("model_settings", {})
        # The checkpoint is authoritative; limits are filled after its first load.
        info["input_limits"] = {"max_sentences": settings.get("max_sentences", 48),
                                "max_words": settings.get("max_words", 64)}
    return run, info


class BaselineServer(ThreadingHTTPServer):
    def __init__(self, run_dir: Path | None = None, port: int = 8000, *, runs_root: Path | None = None, manifest_dir: Path = Path("data/splits")):
        if (run_dir is None) == (runs_root is None):
            raise ValueError("Chọn --run-dir hoặc --runs-root.")
        self.multi_set = runs_root is not None
        self._manifest_dir = manifest_dir
        self._run_dirs, self._runs, self._catalog, self._contexts = {}, {}, {}, {}
        self._cache_lock = threading.Lock()
        if self.multi_set:
            for essay_set in range(1, 9):
                parent = runs_root / f"set-{essay_set}"
                selection = _read_selection(parent / "final-selection.json", self._manifest_dir / f"set-{essay_set}-v1.json")
                if set(selection["selections"]) != {"ridge", "han"} or selection["essay_set"] != essay_set:
                    raise ValueError("Cần đủ hai model đã khóa cho từng set.")
                for model, entry in selection["selections"].items():
                    self._register(parent / entry["run_directory"], expected=(essay_set, model))
            self.default_key = (1, "han")
        else:
            self._register(run_dir)
            self.default_key = next(iter(self._catalog))
        demo_dir = Path(__file__).resolve().parents[2] / "demo"
        if not (demo_dir / "index.html").is_file():
            raise FileNotFoundError("Chưa tìm thấy demo/index.html trong thư mục dự án.")
        # Keep the original public attributes for single-run API users/tests.
        self.run, self.model, self.model_info, self._prediction_lock = self.context(self.default_key)
        handler = partial(BaselineHandler, directory=str(demo_dir))
        super().__init__(("127.0.0.1", port), handler)

    def _register(self, run_dir, expected=None):
        run, info = _run_metadata(run_dir)
        key = (run["essay_set"], run["model"])
        if expected is not None and key != expected:
            raise ValueError("Run không khớp set/model đã khóa.")
        self._run_dirs[key], self._runs[key], self._catalog[key] = run_dir, run, info

    def request_key(self, essay_set, model=None):
        if type(essay_set) is not int:
            if not self.multi_set:
                raise ValueError(f"Mô hình đang nạp chỉ chấm đề {self.default_key[0]}.")
            raise ValueError("Mã đề phải là số nguyên.")
        model = self.default_key[1] if model is None else model
        if not isinstance(model, str) or model not in ("ridge", "han"):
            raise ValueError("Model phải là han hoặc ridge.")
        key = (essay_set, model)
        if key not in self._catalog:
            if not self.multi_set and essay_set != self.default_key[0]:
                raise ValueError(f"Mô hình đang nạp chỉ chấm đề {self.default_key[0]}.")
            raise ValueError("Set/model chưa có checkpoint trong ứng dụng này.")
        return key

    def context(self, key):
        with self._cache_lock:
            if key not in self._contexts:
                path, run = self._run_dirs[key], self._runs[key]
                if self.multi_set:
                    _read_selection(path.parent / "final-selection.json", self._manifest_dir / f"set-{key[0]}-v1.json")
                current, info = _run_metadata(path)
                if current != run:
                    raise ValueError("Run metadata đã thay đổi sau khi khởi động.")
                if key[1] == "ridge":
                    model = load_ridge(path / "model.pkl")
                else:
                    from essay_scoring.models.han import HANPredictor

                    model = HANPredictor.from_path(path / "model.pt", SCORE_RANGES[key[0]], device="cpu")
                    info["input_limits"] = {"max_sentences": model.max_sentences, "max_words": model.max_words}
                self._add_limit_description(info)
                self._catalog[key] = info
                self._contexts[key] = (run, model, info, threading.Lock())
            return self._contexts[key]

    @staticmethod
    def _add_limit_description(info):
        if "input_limits" in info:
            limits = info["input_limits"]
            limits["description"] = (
                f"HAN chỉ dùng {limits['max_sentences']} đoạn token đầu tiên, "
                f"mỗi đoạn tối đa {limits['max_words']} token. Câu dài tính thành nhiều đoạn; "
                "phần vượt giới hạn không được chấm."
            )

    def metadata(self, key):
        info = self._catalog[key]
        self._add_limit_description(info)
        return info


class BaselineHandler(SimpleHTTPRequestHandler):
    def _json(self, status: int, payload: dict) -> None:
        content = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(content)

    def do_GET(self) -> None:
        url = urlsplit(self.path)
        if url.path == "/api/models":
            self._json(200, {"models": [self.server.metadata(k) for k in sorted(self.server._catalog)],
                             "default": {"essay_set": self.server.default_key[0], "model": self.server.default_key[1]},
                             "multi_set": self.server.multi_set})
            return
        if url.path in ("/api/model", "/api/example"):
            try:
                query = parse_qs(url.query, keep_blank_values=True)
                if any(len(values) != 1 for values in query.values()):
                    raise ValueError("Tham số truy vấn không hợp lệ.")
                essay_set = int(query.get("essay_set", [str(self.server.default_key[0])])[0])
                if url.path == "/api/example":
                    if essay_set not in {k[0] for k in self.server._catalog}:
                        raise ValueError("Mã đề chưa được nạp.")
                    filename = prompt_info(essay_set)["example_file"]
                    essay = (Path(self.directory) / "examples" / "all-sets" / filename).read_text(encoding="utf-8")
                    self._json(200, {"essay_set": essay_set, "essay": essay,
                                     "description": "Bài minh họa tự soạn, không phải bài có điểm chuẩn."})
                else:
                    key = self.server.request_key(essay_set, query.get("model", [None])[0])
                    self._json(200, self.server.metadata(key))
            except (ValueError, OSError) as error:
                self._json(400, {"error": str(error)})
            return
        super().do_GET()

    def do_POST(self) -> None:
        if urlsplit(self.path).path != "/api/predict":
            self._json(404, {"error": "Không tìm thấy chức năng này."})
            return
        if self.headers.get_content_type() != "application/json":
            self._json(415, {"error": "Yêu cầu chấm điểm cần có định dạng JSON."})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= MAX_REQUEST_BYTES:
                raise ValueError("Nội dung gửi lên bị trống hoặc vượt quá 1 MB.")
            payload = json.loads(self.rfile.read(length))
            if not isinstance(payload, dict):
                raise ValueError("Dữ liệu cần có mã đề và nội dung bài luận.")
            essay_set = payload.get("essay_set")
            key = self.server.request_key(essay_set, payload.get("model"))
            essay = payload.get("essay")
            if not isinstance(essay, str) or not essay.strip():
                raise ValueError("Vui lòng nhập nội dung bài luận.")
        except (json.JSONDecodeError, UnicodeDecodeError):
            self._json(400, {"error": "Dữ liệu gửi lên chưa đúng định dạng JSON."})
            return
        except ValueError as error:
            self._json(400, {"error": str(error)})
            return

        try:
            run, model, info, lock = self.server.context(key)
            with lock:
                predicted, = model.predict([essay.strip()])
            result = prediction_result(run, float(predicted))
        except Exception as error:
            self.log_error("Prediction failed: %s", error)
            self._json(500, {"error": "Chưa chấm được bài lúc này. Vui lòng thử lại."})
            return
        self._json(200, result)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--run-dir", type=Path, help="Serve one run (legacy single-model mode).")
    source.add_argument("--runs-root", type=Path, help="Serve eight finalized Ridge/HAN pairs.")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    if not 0 <= args.port <= 65535:
        parser.error("Cổng phải nằm trong khoảng 0 đến 65535.")
    try:
        if args.run_dir is not None:
            server = BaselineServer(args.run_dir, args.port)
        elif args.runs_root is not None or DEFAULT_RUNS_ROOT.exists() or LEGACY_RUNS_ROOT.exists():
            root = args.runs_root or (DEFAULT_RUNS_ROOT if DEFAULT_RUNS_ROOT.exists() else LEGACY_RUNS_ROOT)
            server = BaselineServer(port=args.port, runs_root=root)
        else:
            server = BaselineServer(Path("outputs/set-1/han-v2"), args.port)
        with server:
            print(
                f"Demo http://127.0.0.1:{server.server_port} | {server.model_info['name']} "
                f"| essay set {server.run['essay_set']}", flush=True,
            )
            server.serve_forever()
    except FileNotFoundError as error:
        parser.exit(2, f"Chưa mở được demo: {error}\nTải checkpoint theo mục Checkpoint đề 1 trong README.\n")
    except (OSError, ValueError) as error:
        parser.exit(2, f"Chưa mở được demo: {error}\n")
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
