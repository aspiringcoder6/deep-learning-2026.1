"""Serve the local essay-scoring interface with a trained Ridge pipeline."""

import argparse
import json
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from essay_scoring.__main__ import _read_run, prediction_result
from essay_scoring.data import SCORE_RANGES
from essay_scoring.models.ridge import load_ridge

MAX_REQUEST_BYTES = 1_048_576


class BaselineServer(ThreadingHTTPServer):
    def __init__(self, run_dir: Path, port: int = 8000):
        self.run = _read_run(run_dir)
        if self.run.get("model") != "ridge":
            raise ValueError("Demo baseline cần một run TF-IDF + Ridge.")
        essay_set = self.run.get("essay_set")
        if type(essay_set) is not int or essay_set not in SCORE_RANGES:
            raise ValueError("Mã đề trong run.json không hợp lệ.")
        self.model = load_ridge(run_dir / "model.pkl")
        low, high = SCORE_RANGES[essay_set]
        self.model_info = {
            "model": "ridge", "name": "TF-IDF + Ridge", "run": run_dir.name,
            "essay_set": essay_set, "score_range": {"min": low, "max": high},
        }
        demo_dir = Path(__file__).resolve().parents[2] / "demo"
        if not (demo_dir / "index.html").is_file():
            raise FileNotFoundError("Chưa tìm thấy demo/index.html trong thư mục dự án.")
        handler = partial(BaselineHandler, directory=str(demo_dir))
        super().__init__(("127.0.0.1", port), handler)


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
        if urlsplit(self.path).path == "/api/model":
            self._json(200, self.server.model_info)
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
            if type(essay_set) is not int or essay_set != self.server.run["essay_set"]:
                raise ValueError(f"Mô hình đang nạp chỉ chấm đề {self.server.run['essay_set']}.")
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
            predicted, = self.server.model.predict([essay.strip()])
            result = prediction_result(self.server.run, float(predicted))
        except Exception as error:
            self.log_error("Prediction failed: %s", error)
            self._json(500, {"error": "Chưa chấm được bài lúc này. Vui lòng thử lại."})
            return
        self._json(200, result)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=Path("outputs/set-1/ridge-v2"))
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    if not 0 <= args.port <= 65535:
        parser.error("Cổng phải nằm trong khoảng 0 đến 65535.")
    try:
        with BaselineServer(args.run_dir, args.port) as server:
            print(
                f"Demo http://127.0.0.1:{server.server_port} | TF-IDF + Ridge "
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
