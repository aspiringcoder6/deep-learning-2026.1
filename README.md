# ASAP-AES · chấm điểm bài luận

Repo này đọc bài luận có nhãn của ASAP-AES, cố định train/validation/test cho từng mã đề, và cung cấp metric QWK/MSE, mô hình Ridge/HAN cùng demo chấm điểm chạy local. Bản bàn giao đầu tiên khảo sát **essay_set 1**. Application hiện ưu tiên **8 set × HAN H06/Ridge được chọn trên validation** tại `outputs/application/selected-v1`; nếu chưa có bundle mới thì dùng bản `outputs/all-sets/mps-v1` lịch sử. Các kết quả Tasks 01–08 vẫn là bản set 1 lịch sử và được giữ nguyên.


Báo cáo tổng hợp các cấu hình đã chạy: **[report.md](report.md)**. Cấu hình canonical nằm trong [configs/experiments.json](configs/experiments.json). Nhánh `improved-model` chứa sẵn **16 checkpoint được chọn cho ứng dụng** tại [outputs/application/selected-v1](outputs/application/selected-v1), cùng metadata và checksum (41 file, khoảng 39,4 MiB). Dataset, GloVe gốc và checkpoint của các run thử nghiệm khác vẫn không có trong Git.

## Application với model được chọn trên validation

Sau khi clone nhánh `improved-model` và cài môi trường theo hướng dẫn bên dưới, chạy trực tiếp với checkpoint đã có trong repo; inference không cần dataset ASAP hoặc file GloVe riêng:

```sh
.venv/bin/python -m essay_scoring.demo
# Hoặc chọn rõ bundle:
.venv/bin/python -m essay_scoring.demo --runs-root outputs/application/selected-v1 --port 8000
```

Mở http://127.0.0.1:8000. Chọn mã đề và HAN/Ridge như giao diện hiện có. Hai model được phục vụ riêng, không cộng/trộn điểm.

| Set | HAN H06: GloVe100 fine-tune, training seed | Ridge được chọn theo validation NMSE |
|---|---|---|
| 1 | 43 | Word TF-IDF + standardized word count, alpha=1 |
| 2 | 43 | Word TF-IDF, alpha=0.1 |
| 3 | 43 | Word TF-IDF + standardized word count, alpha=1 |
| 4 | 43 | Word TF-IDF, alpha=1 |
| 5 | 42 | Word TF-IDF + standardized word count, alpha=1 |
| 6 | 43 | Word TF-IDF, alpha=1 |
| 7 | 43 | Word TF-IDF, alpha=1 |
| 8 | 43 | Word TF-IDF, alpha=1 |

HAN giữ 48 chunks × 64 token, BiGRU hidden32 mỗi chiều và attention cả hai cấp, dropout0.2; checkpoint chứa embedding nên không cần file GloVe khi inference. Split seed42 không thay đổi; training seed được lưu riêng. Ridge dùng word unigram/bigram tối đa30.000 features; scaler word count chỉ fit train.

Theo lựa chọn ưu tiên accuracy, bundle dùng cả các Ridge thêm độ dài ở set1/3/5. Chúng vẫn dễ tăng điểm với nội dung lặp. HAN cũng chưa giải quyết hoàn toàn repetition/UNK; app không có bộ phát hiện off-topic đã calibrate.

[application-models.json](outputs/application/selected-v1/application-models.json) lưu nguồn checkpoint, seed, validation metrics và checksum, khớp [configs/application-selected-v1.json](configs/application-selected-v1.json). Mỗi cặp được khóa bằng final-selection schema2. Git lưu trực tiếp các file model, không cần Git LFS hoặc tải ZIP để chạy bundle này. Metrics của các checkpoint đã được chọn không phải mean3 seeds hoặc final-test metrics; validation selection có optimistic bias. Các bảng v1/MPS ở phần dưới là lịch sử.

Đóng gói lại vào đường dẫn mới từ các experiment artifacts hiện có, không train hoặc chạy test:

```sh
.venv/bin/python scripts/prepare_application.py --output-root outputs/application/selected-v2 --ridge-policy accuracy
```

Builder từ chối ghi đè bundle có sẵn, so prediction/metrics trên validation trước và sau chuyển định dạng HAN, và giữ checkpoint lịch sử nguyên vẹn. `--ridge-policy robustness` bỏ các Ridge dùng độ dài nếu muốn tạo một bundle riêng.

## Cấu trúc

| Đường dẫn | Nội dung |
| --- | --- |
| `src/essay_scoring/data.py` | Đọc TSV, làm sạch, tạo và kiểm manifest |
| `src/essay_scoring/metrics.py` | QWK và MSE theo thang điểm gốc |
| `src/essay_scoring/models/` | Ridge và Hierarchical Attention Network |
| `data/splits/set-1-v1.json` | Manifest cố định theo `essay_id`, seed 42 |
| `data/analysis/set-1-summary.json` | Thống kê đề 1 |
| `outputs/asap-aes/experiments.xlsx` | Tab **Thí nghiệm**, lý do chọn đề và phân phối điểm |
| `demo/index.html` | Giao diện nhập bài luận và hiển thị điểm HAN/Ridge |
| `src/essay_scoring/demo.py` | Server local nạp checkpoint và phục vụ giao diện |

## Cài môi trường

Dự án yêu cầu Python 3.11+; môi trường đã kiểm tra dùng **Python 3.12.16**. Giữ môi trường `.venv` hiện có nếu đã cài. Trên macOS/Linux, từ thư mục repo hoặc source ZIP đã giải nén, tạo môi trường mới khi cần:

```bash
python3.12 -m venv .venv
# Chỉ trên Linux: cài PyTorch CPU trước để tránh kéo CUDA.
# .venv/bin/python -m pip install 'torch==2.15.0' --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install -r requirements-verified.txt
.venv/bin/python -m pip install --no-deps -e .
```

`requirements-verified.txt` ghi các phiên bản thực tế đã dùng trong Tasks 01–07. Đó là môi trường macOS đã kiểm tra, không phải chứng nhận mọi nền tảng đều có wheel tương ứng. `pyproject.toml` vẫn giữ khoảng phiên bản được hỗ trợ. Chỉ chạy Ridge có thể dùng `requirements-demo.txt` rồi cài package với `--no-deps`; HAN cần PyTorch. Trong PowerShell, dùng `.\venv\Scripts\python.exe` thay `.venv/bin/python` và `python -m venv .venv` để tạo môi trường.

Máy benchmark đã kiểm tra: **Apple M6, arm64, macOS 27.2.1, 12 CPU logic, 32 GiB RAM**. Python 3.12.16, NumPy 2.5.5, scikit-learn 1.10.0, SciPy 1.18.1, PyTorch 2.15.0. Xem `reports/task01/verification.json` và `reports/task06/inference-benchmark.json`.

Checkpoint Ridge được tạo với **scikit-learn 1.9.1**. Môi trường 1.10.0 phát cảnh báo `InconsistentVersionWarning`, nhưng đã tái lập các kết quả validation được duyệt và dự đoán demo. Điều này không bảo đảm pickle tương thích với mọi phiên bản khác. `requirements-demo.txt` giữ các phiên bản Ridge gốc để tham khảo; không thay môi trường đã duyệt chỉ để tắt cảnh báo. Chỉ mở checkpoint từ bản phát hành tin cậy.

## Dữ liệu có nhãn

Tải `training_set_rel3.tsv` từ [ASAP-AES trên Kaggle](https://www.kaggle.com/competitions/asap-aes/data) vào `data/raw/`. Kaggle có thể yêu cầu đăng nhập và chấp nhận điều khoản. Bản sao công khai đã dùng để kiểm tra repo là [TasfiaS/ASAP-AES trên Hugging Face](https://huggingface.co/datasets/TasfiaS/ASAP-AES/blob/main/training_set_rel3.tsv), SHA-256 `cf04127eaff3224ce4aab64654e62e5738d3d672c61bb998546dd1674c60d312` (16.337.165 byte). File gốc được bỏ qua bởi Git vì chứa bài viết của học sinh.

Loader đọc bốn trường bắt buộc `essay_id`, `essay_set`, `essay`, `domain1_score`. Dữ liệu tải về có 12.976 hàng; cả bốn cột đều hiện diện và `domain1_score` có nhãn ở mọi hàng. File dùng mã hóa Latin-1, nên loader tự thử UTF-8 rồi Latin-1. Để tải đúng bản sao được ghi nhận và kiểm checksum mà không ghi đè dữ liệu có sẵn:

```bash
mkdir -p data/raw
if [ ! -e data/raw/training_set_rel3.tsv ]; then
  curl --fail --location 'https://huggingface.co/datasets/TasfiaS/ASAP-AES/resolve/main/training_set_rel3.tsv' --output data/raw/training_set_rel3.tsv
fi
.venv/bin/python - <<'PYDATA'
import hashlib
from pathlib import Path
p = Path('data/raw/training_set_rel3.tsv')
assert hashlib.sha256(p.read_bytes()).hexdigest() == 'cf04127eaff3224ce4aab64654e62e5738d3d672c61bb998546dd1674c60d312'
print('Dataset checksum OK')
PYDATA
```

Dataset không nằm trong source ZIP. Người nhận phải lấy dữ liệu từ nguồn được phép và tuân thủ điều khoản Kaggle/nguồn cung cấp; dự án không khẳng định quyền phân phối lại dữ liệu thô. Manifest và thống kê đã có sẵn, không cần tạo lại để chạy ứng dụng. `prepare` chỉ dành cho tái lập bước chuẩn bị dữ liệu khi có chủ đích:

```bash
.venv/bin/python -m essay_scoring prepare --essay-set 1 --seed 42
```

Lệnh sẽ không ghi đè manifest đã chốt nếu kết quả khác. Đề 1 có 1.783 bài sau làm sạch (không có bài trống hoặc trùng nội dung), [thang rubric **2–12**](https://aclanthology.org/2022.coling-1.240/). Thống kê độ dài và phân phối chỉ tính trên **train**: trung vị 367 từ; điểm 8 có 537/1.427 bài (37,6%). Đề này có số bài đủ lớn, độ dài phù hợp với cả TF-IDF và HAN, và thang điểm có nhiều mức để so sánh QWK/MSE. Chi tiết ở tab **Thí nghiệm** và `data/analysis/set-1-summary.json`.

## Quy ước dự đoán

Đầu vào thống nhất là mã đề và nội dung bài luận:

```json
{"essay_set": 1, "essay": "..."}
```

Đầu ra thống nhất là điểm dự đoán trên thang gốc và giới hạn thang điểm; `rounded_score` dùng để tính QWK:

```json
{"essay_set": 1, "predicted_score": 8.4, "rounded_score": 8, "score_range": {"min": 2, "max": 12}}
```

Lệnh `predict` cũng trả thêm tên mô hình. Giá trị điểm được chặn vào thang rubric; làm tròn `.5` lên mức kế tiếp. MSE dùng giá trị liên tục đã chặn, QWK dùng giá trị đã làm tròn. QWK trả `null` khi cả hai dãy cùng là một điểm cố định.

## Chia tập và giữ test riêng

`prepare` loại bài trống, chuẩn hóa chữ hoa/thường và khoảng trắng để bỏ bản trùng (giữ `essay_id` thấp nhất), rồi xáo trộn với seed 42. Manifest phiên bản 1 ghi checksum dữ liệu, seed, quy tắc làm sạch và danh sách `essay_id` từng tập. Với đề 1: train **1.427**, validation **178**, test **178**. Hàm kiểm tra xác nhận mọi ID xuất hiện đúng một lần, đúng seed, và không có nội dung trùng giữa các tập.

Huấn luyện chỉ dùng train và validation từ manifest. Thống kê khảo sát về độ dài và điểm chỉ dùng train. Sau khi so sánh các run trên validation, lệnh `finalize` khóa một run Ridge và một run HAN trong cùng `final-selection.json` (schema 2), cùng dataset và manifest. Mỗi mục giữ lý do, metric validation và checksum run/checkpoint/dataset/manifest. `evaluate --final-model` chỉ mở test khi cả hai run đã khóa và toàn bộ kiểm tra integrity đã thành công; không dùng kết quả test để chọn siêu tham số.

### Tái lập huấn luyện tùy chọn

Không cần huấn luyện để chạy ứng dụng hoặc đọc kết quả đã duyệt. Các lệnh sau tạo **run mới**, không thay thế checkpoint v2 đã chốt. Khác biệt môi trường có thể làm thay đổi kết quả huấn luyện. Không dùng test để chọn lại siêu tham số hoặc model.

```bash
.venv/bin/python -m essay_scoring train --essay-set 1 --model ridge --seed 42 --run-dir outputs/reproduction/set-1/ridge-new
.venv/bin/python -m essay_scoring train --essay-set 1 --model han --seed 42 --epochs 5 --batch-size 16 --run-dir outputs/reproduction/set-1/han-new
```

### Khóa hai checkpoint đã chọn

Source delivery đã chứa `outputs/set-1/final-selection.json` đã duyệt. Với checkpoint chính thức đã khôi phục, các lệnh cùng run và lý do dưới đây là idempotent. Không xóa hoặc thay khóa hiện có để chuyển sang run khác:

```bash
.venv/bin/python -m essay_scoring finalize --run-dir outputs/set-1/ridge-v2 --note 'Ridge v2 is the established baseline; retained for a fair held-out comparison.'
.venv/bin/python -m essay_scoring finalize --run-dir outputs/set-1/han-v2 --note 'HAN v2 is the selected deep learning model; best checkpoint selected using validation MSE; retained for a fair held-out comparison.'
```

Chạy lại `finalize` với cùng run và lý do không thay đổi file khóa. Không được thay thế run đã khóa. Có thể dùng `finalize --manifest path/to/manifest.json` cho manifest tùy chọn. Schema cũ bị từ chối và giữ nguyên; cần migration được review riêng, không xóa file để bỏ qua bảo vệ. Trạng thái chỉ có một model chưa cho phép mở test.

Run ghi checksum dữ liệu, checksum manifest, seed, ID chia tập và metric validation trong `run.json`. Mỗi run cần thư mục mới. Chỉ mở checkpoint đáng tin cậy: Ridge dùng Python pickle.

## Checkpoint đề 1

Hai run `ridge-v2` và `han-v2` được train lại vì bản bàn giao v1 thiếu checkpoint. Các run v2 dùng manifest đề 1 đã chốt, seed 42, với 1.427 bài train và 178 bài validation. HAN train 5 epoch và chọn epoch 3 theo MSE validation. Gói phát hành có cả hai model, `run.json`, log HAN, manifest, checksum từng file và phiên bản thư viện đã dùng. [Bản phát hành ASAP set 1 v2](https://github.com/aspiringcoder6/deep-learning-2026.1/releases/tag/asap-set1-v2)

| Run | QWK validation | MSE validation |
| --- | ---: | ---: |
| `ridge-v2` | 0.722835 | 0.952226 |
| `han-v2` | 0.715822 | 0.987638 |

Bản phát hành hiện có được tạo trên Windows/Python 3.12/PyTorch CPU; không có release mới được xuất bản trong quá trình bàn giao. Trên macOS/Linux, tải vào thư mục tạm, kiểm archive và từng member trước khi khôi phục **chỉ hai checkpoint còn thiếu**. Metadata và manifest trong source delivery được giữ nguyên:

```bash
release_dir=$(mktemp -d)
models_zip="$release_dir/asap-set1-v2.zip"
curl --fail --location 'https://github.com/aspiringcoder6/deep-learning-2026.1/releases/download/asap-set1-v2/asap-set1-v2.zip' --output "$models_zip"
.venv/bin/python - "$models_zip" <<'PYMODELS'
import hashlib
import sys
import zipfile
from pathlib import Path
archive = Path(sys.argv[1])
assert hashlib.sha256(archive.read_bytes()).hexdigest() == '8858723b2400e91728dd289deeadcc57305e2aff1e3fa80cbc41838b936a963c'
with zipfile.ZipFile(archive) as z:
    for line in z.read('CHECKSUMS.sha256').decode().splitlines():
        digest, name = line.split(maxsplit=1)
        assert hashlib.sha256(z.read(name.lstrip('*'))).hexdigest() == digest
    for name in ('ridge-v2/run.json', 'han-v2/run.json'):
        assert (Path('outputs/set-1') / name).read_bytes().replace(b'\r\n', b'\n') == z.read(name).replace(b'\r\n', b'\n')
    assert Path('data/splits/set-1-v1.json').read_bytes().replace(b'\r\n', b'\n') == z.read('split-manifest.json').replace(b'\r\n', b'\n')
    for name in ('ridge-v2/model.pkl', 'han-v2/model.pt'):
        dest = Path('outputs/set-1') / name
        content = z.read(name)
        if dest.exists():
            assert hashlib.sha256(dest.read_bytes()).digest() == hashlib.sha256(content).digest()
        else:
            dest.parent.mkdir(parents=True, exist_ok=True)
            with dest.open('xb') as f:
                f.write(content)
print('Official archive and checkpoint checksums OK; existing metadata preserved')
PYMODELS
```

Archive SHA-256: `8858723b2400e91728dd289deeadcc57305e2aff1e3fa80cbc41838b936a963c`. Ridge checkpoint: `4a9bfdd31a1143b6706713fb4711ad6f0f8bd6cb0602e05986edfd952b918c98`. HAN checkpoint: `503d45278ce4ff902c2d7781a8f14af81334c96580acddee1cb49d350f45acce`. Không cài `requirements-cpu.txt` của archive Windows một cách mù quáng trên macOS; dùng phần môi trường ở trên.

Metric validation của v2 được tính lại từ checkpoint đã nạp. Kiểm tra reload dùng batch size đã lưu và so sánh điểm liên tục với `rel_tol=1e-5`, `abs_tol=1e-6`. Checksum JSON tương thích với LF và CRLF, kể cả checksum cũ. TV3 dùng validation để chọn run trước khi gọi `finalize` và mở test.

## Demo local

Dùng môi trường `.venv` đã cài theo mục Cài môi trường và checkpoint đã tải theo mục Checkpoint đề 1. HAN cần PyTorch; chỉ chạy Ridge có thể dùng `requirements-demo.txt` và cài package với `--no-deps` như trước. Trên macOS tại thư mục repo:

```bash
# Mặc định: HAN v2, CPU
.venv/bin/python -m essay_scoring.demo
.venv/bin/python -m essay_scoring.demo --run-dir outputs/set-1/han-v2
# Chọn baseline Ridge v2
.venv/bin/python -m essay_scoring.demo --run-dir outputs/set-1/ridge-v2
```

Trong PowerShell, thay `.venv/bin/python` bằng `.\venv\Scripts\python.exe`.

Mở `http://127.0.0.1:8000`, dán bài luận tiếng Anh của đề 1 rồi bấm **Chấm điểm**. Giao diện hiển thị tên model/run, mã đề, điểm làm tròn theo thang 2–12 và điểm dự đoán liên tục. Ô đề bài dùng để tham khảo. Bài luận trống hoặc chỉ có khoảng trắng sẽ bị từ chối.

Server kiểm checksum checkpoint với `run.json` trước khi nạp. Mô hình chỉ nạp một lần khi khởi động và được dùng lại cho các yêu cầu; HAN dùng CPU. Các yêu cầu chấm điểm được xử lý tuần tự trong server có luồng để chia sẻ model an toàn. Giao diện lấy thông tin qua `GET /api/model`; `POST /api/predict` giữ định dạng với lệnh `predict`. Dùng `--port 8001` để đổi cổng. HAN không nạp được sẽ báo lỗi, không chuyển sang Ridge.

HAN dùng tối đa **48 đoạn**, mỗi đoạn tối đa **64 token** theo tokenizer hiện có. Câu dài được chia thành nhiều đoạn và tính vào giới hạn 48; các đoạn vượt giới hạn không được chấm. Giao diện hiển thị giới hạn từ metadata mô hình; đây là cảnh báo giới hạn chung, không phải phát hiện cắt ngắn cho từng bài.

Đối chiếu bài tự soạn trong `demo/examples/` và chạy kiểm tra liên quan:

```bash
.venv/bin/python -m unittest discover -s tests -p test_demo.py -v
.venv/bin/python -m unittest discover -s tests -p test_han.py -v
.venv/bin/python scripts/check_baseline_demo.py --run-dir outputs/set-1/han-v2 --report reports/reproduction/http-han.json
.venv/bin/python scripts/check_baseline_demo.py --run-dir outputs/set-1/ridge-v2 --report reports/reproduction/http-ridge.json
```

Script HTTP chỉ dùng hai bài mẫu trong `demo/examples/`, đối chiếu với hàm CLI `predict` trên CPU, kiểm tra yêu cầu lặp lại, số lần khởi tạo mô hình và đầu vào không hợp lệ. Không đọc dataset, không chạy validation/test, không tự động hóa trình duyệt.

Mở demo bằng server trên; mở trực tiếp file HTML hoặc dùng `python -m http.server` sẽ không có API chấm điểm.

## Tái lập kết quả vào vị trí mới

Đây là các lệnh **tái lập tùy chọn**, không phải bước khởi động ứng dụng. Các kết quả gốc trong `reports/task01`–`reports/task07` và `outputs/set-1/*-v2/test-results.json` đã được duyệt, không được ghi đè. Chọn vị trí mới cho mỗi lần chạy; không tái lập test hoặc benchmark chỉ để thay số liệu đã duyệt.

### Validation trên CPU

CLI `evaluate` mở **test**, không dùng nó cho validation. Đoạn sau gọi các hàm hiện có, nạp đúng validation IDs, kiểm khóa/checksum trước khi nạp model, và lưu vào thư mục mới. Nó không tạo lại manifest và không mở test essays:

```bash
.venv/bin/python - <<'PYVALIDATION'
import csv
import json
from pathlib import Path
from essay_scoring.__main__ import _predict, _read_run, _read_selection
from essay_scoring.data import load_training_split
from essay_scoring.metrics import clip_scores, round_scores, evaluate_scores
out = Path('reports/reproduction/validation')
out.mkdir(parents=True, exist_ok=False)
manifest = Path('data/splits/set-1-v1.json')
_read_selection(Path('outputs/set-1/final-selection.json'), manifest)
split, fingerprint = load_training_split(Path('data/raw/training_set_rel3.tsv'), manifest, 1)
essays = split['validation']
assert len(essays) == 178
predictions = {}
for model in ('ridge', 'han'):
    run_dir = Path('outputs/set-1') / (model + '-v2')
    run = _read_run(run_dir)
    predicted = _predict(run_dir, run, [e.text for e in essays], device='cpu')
    predictions[model] = clip_scores(predicted, (2, 12))
    result = {'model': model, 'sample_count': len(essays), 'dataset_sha256': fingerprint,
              'metrics': evaluate_scores([e.score for e in essays], predicted, (2, 12))}
    (out / (model + '-metrics.json')).write_text(json.dumps(result, indent=2) + '\n')
with (out / 'validation-predictions.csv').open('x', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['essay_id', 'actual_score', 'ridge_predicted_score', 'ridge_rounded_score', 'han_predicted_score', 'han_rounded_score'])
    rounded = {m: round_scores(p) for m, p in predictions.items()}
    for i, e in enumerate(essays):
        writer.writerow([e.essay_id, e.score, predictions['ridge'][i], rounded['ridge'][i], predictions['han'][i], rounded['han'][i]])
PYVALIDATION
```

Task 02 là bằng chứng validation gốc. So sánh dự đoán theo `rel_tol=1e-5`, `abs_tol=1e-6`, yêu cầu QWK giống nhau và ghi mọi khác biệt. Không tăng tolerance để lấy PASS.

### Held-out test đã chốt

Chỉ chạy khi được phép mở test. Cả Ridge/HAN phải có trong khóa; CLI kiểm checksum run, checkpoint, dataset và manifest trước khi tải test. `--output` từ chối file đã tồn tại. Dự đoán và metric được tạo từ cùng một lần inference:

```bash
.venv/bin/python -m essay_scoring evaluate --final-model --run-dir outputs/set-1/ridge-v2 --device cpu --output reports/reproduction/test/ridge-test-results.json
.venv/bin/python -m essay_scoring evaluate --final-model --run-dir outputs/set-1/han-v2 --device cpu --output reports/reproduction/test/han-test-results.json
```

### Benchmark không ghi đè

Mỗi lần chạy cần cả thư mục kết quả và archive path mới; cả hai được kiểm tra trước khi worker bắt đầu. `--output-dir` phải nằm trong repo để ZIP dùng đường dẫn tương đối. Thư mục kết quả và archive phải tách biệt:

```bash
.venv/bin/python scripts/benchmark_inference.py --output-dir reports/reproduction/benchmark --archive-path benchmark-reproduction-review.zip
```

Protocol đã duyệt: CPU một luồng tính toán, batch/concurrency 1, 100 bài validation đầu tiên theo manifest, 10 warm-up disjoint tiếp theo, một pass/model trong hai process mới. Latency gồm tiền xử lý, inference, clipping/làm tròn; không gồm HTTP, import, nạp model/dataset hay warm-up. P95 là nearest rank `ceil(0.95*N)`. Throughput là số bài chia tổng thời gian inference đo được. Peak RSS là high-water mark của process gồm runtime libraries và allocations; không phải riêng bộ nhớ tham số. Xem số liệu gốc ở `reports/task06/`.

### Kiểm thử và nghiệm thu trình duyệt

```bash
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python scripts/check_baseline_demo.py --run-dir outputs/set-1/han-v2 --report reports/reproduction/http-han.json
.venv/bin/python scripts/check_baseline_demo.py --run-dir outputs/set-1/ridge-v2 --report reports/reproduction/http-ridge.json
```

Task 07 đã chạy **44 tests PASS**, không failures/errors/skips, và cả hai HTTP smoke tests PASS. Không cần chạy lại để đọc bằng chứng. Script HTTP chỉ dùng hai demo essays, không đánh giá validation/test. Khi tái lập, chọn report path chưa có sẵn.

Browser acceptance **NOT RUN / pending manual** vì browser host không sẵn sàng và native Chrome launch timeout. HTTP PASS không thay cho browser PASS. Các bước còn lại:

1. Chạy `.venv/bin/python -m essay_scoring.demo`, mở `http://127.0.0.1:8000`.
2. Xác nhận HAN, `han-v2`, đề 1, thang 2–12 và cảnh báo giới hạn input.
3. Dán nội dung `demo/examples/essay-set-1.txt` vào ô Bài luận, bấm Chấm điểm. Kiểm tra điểm làm tròn **8**, điểm liên tục hiển thị **7.846**, thang **2–12**. Có thể chụp màn hình kết quả.
4. Xóa bài, gửi lại; phải hiện “Vui lòng nhập nội dung bài luận.” và không có điểm.
5. Dừng server bằng Ctrl-C. Ghi nhận người kiểm tra, thời điểm và kết quả riêng; không ghi đè bằng chứng gốc.

## Kết quả cuối đã duyệt

Nguồn máy đọc được: `reports/final-results.json`, chứa số đầy đủ và đường dẫn provenance. Validation/test mỗi tập 178 bài; latency đo 100 bài validation. Bảng dưới làm tròn 6 chữ số thập phân, agreement là tỷ lệ 0–1:

| Metric | Ridge v2 | HAN v2 |
|---|---:|---:|
| Validation QWK | 0.722835 | 0.715822 |
| Validation MSE | 0.952226 | 0.987638 |
| Test QWK | 0.708525 | 0.752031 |
| Test MSE | 1.059968 | 1.029059 |
| Test MAE | 0.799545 | 0.789554 |
| Within one point (rate) | 0.870787 | 0.870787 |
| Mean latency (ms) | 0.297362 | 0.859521 |
| Median latency (ms) | 0.286521 | 0.853646 |
| P95 latency (ms) | 0.431083 | 1.156542 |
| Throughput (essays/s) | 3362.903795 | 1163.438963 |
| Checkpoint (MiB) | 1.364836 | 3.863428 |
| Final peak RSS (MiB) | 239.406250 | 323.250000 |

Task 07 error analysis nằm ở `reports/task07/error-analysis.json` và `.md`; không có bài luận đầy đủ trong các artifact bàn giao. Workbook `outputs/asap-aes/experiments.xlsx`, sheet **Thí nghiệm**, giữ phần khảo sát và bổ sung kết quả validation/test v2 tại A41:C52.

## Giới hạn và nội dung bàn giao

Các run/application trong bản bàn giao Tasks 01–08 chỉ hỗ trợ **ASAP-AES essay set 1, thang 2–12**; phần mở rộng 8 set bên dưới có kết quả riêng. CLI có các mã đề khác cho nghiên cứu, nhưng chúng chưa được xác nhận bởi các run bàn giao. HAN có giới hạn 48 đoạn/64 token nêu trên. Nhóm điểm hiếm và hai đầu thang khó dự đoán; cả hai model có xu hướng kéo dự đoán về trung tâm. Các kết quả chỉ thuộc một frozen split, không chứng minh ý nghĩa thống kê hay khả năng tổng quát cho mọi đề bài.

Đây là prototype **hỗ trợ chấm**, không phải hệ thống đã được thẩm định để thay người chấm. Cần đánh giá rubric, độ công bằng và ngữ cảnh sử dụng trước triển khai thực tế. Cảnh báo phiên bản scikit-learn, giới hạn phép đo latency/RSS và nghiệm thu browser còn chờ được ghi nhận rõ ở trên.

`deep-learning-final-source.zip` chứa source, tests, scripts, demo/examples, manifest/thống kê, workbook, selected run metadata/HAN history, final selection và bằng chứng đã duyệt. Dataset thô và binary checkpoint không được đóng gói; người nhận cần tải các artifact ngoài theo hướng dẫn và kiểm checksum. ZIP không phải bản chạy offline. Không có Git history, môi trường `.venv`, caches, credentials hoặc review ZIP cũ. Không có release mới được publish.

## Mở rộng 8 set — kết quả MPS và ứng dụng

Dữ liệu train hoàn tất tại `outputs/all-sets/mps-v1`; tổng hợp gốc tại `reports/all-sets/mps-v1/results.json`. Có 8 HAN train MPS và 8 Ridge CPU, seed 42, HAN 5 epoch/batch 16. Các cặp model được khóa theo validation trước khi chạy test; không chọn lại model bằng kết quả test. Checksum, thứ tự test IDs và metric tính lại từ CSV đã được kiểm tra mà không chạy lại test inference.

Ứng dụng nhiều set (dừng server cũ bằng Ctrl-C trước khi chạy):

```bash
.venv/bin/python -m essay_scoring.demo --runs-root outputs/all-sets/mps-v1
```

Mở `http://127.0.0.1:8000`. Chọn **Mã đề** và **HAN/Ridge**, bấm **Nạp bài mẫu của set** hoặc dán bài của bạn, rồi **Chấm điểm**. Ô đề là tóm tắt cố định theo set. Set 3–6 cần đọc văn bản nguồn qua liên kết trên giao diện. Bài mẫu là bài tự soạn, không có điểm chuẩn; một số ví dụ đọc hiểu được viết ngắn để minh họa. Các model chấm cả bài, chưa có chức năng xác nhận đúng chủ đề hoặc giải thích theo rubric. Cùng một bài có thể được thử với các set khác, nhưng điểm thô giữa các thang khác nhau không so trực tiếp được và điểm cao không chứng minh bài đúng đề.

`GET /api/models` liệt kê 16 lựa chọn. `GET /api/model?essay_set=2&model=han` trả metadata của một lựa chọn; `POST /api/predict` giữ các trường cũ và hỗ trợ thêm `model: "han"` hoặc `"ridge"`. Checkpoint được kiểm tra với khóa và checksum; mỗi model nạp lần đầu khi cần rồi được cache, dự đoán có khóa riêng để dùng an toàn trong HTTP server có luồng. App inference vẫn CPU. Không âm thầm thay model lỗi bằng model khác.

Có thể chỉ mở một model theo giao diện/API cũ:

```bash
.venv/bin/python -m essay_scoring.demo --run-dir outputs/all-sets/mps-v1/set-2/han
.venv/bin/python -m essay_scoring.demo --run-dir outputs/all-sets/mps-v1/set-8/ridge
```

Kết quả test đã lưu (QWK; chưa chứng minh ý nghĩa thống kê):

| Set | Test N | Ridge QWK | HAN QWK |
|---|---:|---:|---:|
| 1 | 178 | 0.708525 | 0.718389 |
| 2 | 180 | 0.594118 | 0.587912 |
| 3 | 172 | 0.532951 | 0.612386 |
| 4 | 176 | 0.717861 | 0.734782 |
| 5 | 180 | 0.685396 | 0.651914 |
| 6 | 180 | 0.732484 | 0.741268 |
| 7 | 156 | 0.724465 | 0.740279 |
| 8 | 72 | 0.466164 | 0.388721 |

HAN có QWK cao hơn ở 5/8 set; không vì vậy thay các lựa chọn đã khóa. Set 8 có 72 mẫu test và kết quả HAN thấp hơn Ridge; cần giữ giới hạn này khi diễn giải. Set 2 chỉ dùng nhãn `domain1_score`, chưa chấm riêng domain2. Test set 1 đã xuất hiện trong quá trình đánh giá trước đây, nên không xem đây là một test hoàn toàn chưa từng được quan sát. MSE từng set có thang điểm khác nhau; xem số đầy đủ trong báo cáo gốc.

Lệnh train tái lập (chỉ người dùng chủ động chạy; chọn output/report mới):

```bash
.venv/bin/python scripts/train_all_sets.py --device mps --output-root outputs/all-sets/mps-v2 --report-dir reports/all-sets/mps-v2 --epochs 5 --batch-size 16 --seed 42 --threads 2
```

`--device cuda` dùng cho máy có CUDA; `--device cpu` dùng CPU; `--device auto` tự chọn GPU khả dụng. Ridge và đánh giá test cuối luôn dùng CPU. `--resume` cần giữ nguyên các tham số và đường dẫn của lần chạy cũ; script kiểm tra lại metadata trước khi dùng tiếp. Không chạy lại chỉ để tìm test score tốt hơn.

Thay đổi ứng dụng và bằng chứng kiểm tra nằm trong `reports/all-sets/application/`. Các ZIP bàn giao Tasks 01–08 là snapshot lịch sử, không được ghi đè và không chứa các checkpoint 8-set mới. Ví dụ thử khác chủ đề được lưu ở `demo/examples/all-sets/`; tóm tắt đề dựa trên [ASAP prompt appendix](https://project-archive.inf.ed.ac.uk/msc/20236741/msc_proj.pdf#page=55), không phân phối lại đầy đủ các văn bản nguồn.
