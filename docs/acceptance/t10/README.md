# T10 Kiểm thử demo baseline

Kiểm tra ngày 01/12/2026 trên bản `main` tại commit `2ebcf4fa6ef057a65184c67d8f031c8c0651ab46`. Luồng mở app, chấm hai bài và đối chiếu với lệnh `predict` đạt các kiểm tra kỹ thuật. [Tiêu chí T10](https://docs.google.com/spreadsheets/d/12bIJ6JFLS3zwrL18Xu33Vlpyt9YVU2vUkHj1d1EMnjQ/edit?gid=1333960088#gid=1333960088&range=A21:K21)

Người phụ trách nghiệm thu là **Ninh Minh Hiếu, TV3**, theo thông tin cung cấp trong chat. Codex thực hiện các thao tác cài đặt, chạy test, chấm trên trình duyệt và đối chiếu CLI trong lần kiểm tra này.

Repo được clone mới vào thư mục riêng, tạo môi trường Python mới và cài đúng phiên bản thư viện trong gói checkpoint phát hành. Môi trường kiểm tra là Windows, Python 3.12.14, NumPy 2.5.4, SciPy 1.18.1, scikit-learn 1.9.1 và PyTorch 2.15.0+cpu. Demo chạy tại `http://127.0.0.1:8001` bằng pipeline `ridge-v2`, đề 1, thang điểm 2–12. [Gói checkpoint](https://github.com/aspiringcoder6/deep-learning-2026.1/releases/tag/asap-set1-v2)

SHA-256 của gói tải về là `8858723b2400e91728dd289deeadcc57305e2aff1e3fa80cbc41838b936a963c`. SHA-256 của `model.pkl` là `4a9bfdd31a1143b6706713fb4711ad6f0f8bd6cb0602e05986edfd952b918c98`, khớp với bản ghi của run.

Hai bài mẫu tổng hợp được dùng để kiểm tra luồng chấm điểm. Ô đề bài để trống trong cả hai lần chấm.

| Bài mẫu | Điểm dự đoán trên giao diện | Điểm dự đoán từ CLI | Điểm làm tròn | Kết quả |
| --- | ---: | ---: | ---: | --- |
| [Bài ngắn, 16 từ](essay-short.txt) | 6.284 | 6.284095793781289 | 6 | Khớp |
| [Bài dài, 90 từ](essay-long.txt) | 7.308 | 7.307852855224802 | 7 | Khớp |

Giao diện hiển thị ba chữ số thập phân. Kết quả JSON từ API và CLI trùng nhau ở toàn bộ các trường, gồm mã đề, tên model, điểm dự đoán, điểm làm tròn và thang điểm.

| Tình huống | Kết quả quan sát |
| --- | --- |
| Mở demo từ bản cài mới | Hiện TF-IDF + Ridge, ridge-v2, đề 1 và thang 2–12 |
| Gửi bài trống | Hiện "Vui lòng nhập nội dung bài luận." |
| Gửi bài chỉ có khoảng trắng | Hiện thông báo nhập nội dung và xóa điểm cũ |
| Sửa bài sau khi đã chấm | Điểm cũ được xóa trước khi chấm bài mới |
| Gửi mã đề 2 tới API của model đề 1 | HTTP 400, thông báo model chỉ chấm đề 1 |
| Tải lại trang | Nạp lại thông tin model và trở về trạng thái chờ nhập bài |

Cả 20 test trong repo đều qua trên môi trường mới. Bộ test có các trường hợp API lỗi, thiếu checkpoint, so sánh hai bài với CLI và tiếp tục phục vụ sau lỗi dự đoán.

Để chạy lại, cài môi trường và tải checkpoint theo [README của dự án](../../../README.md), rồi khởi động demo từ thư mục repo.

```powershell
python -m essay_scoring.demo --run-dir outputs/set-1/ridge-v2 --port 8001
```

Mở `http://127.0.0.1:8001`, dán lần lượt nội dung hai file mẫu và bấm **Chấm điểm**. Đối chiếu với hai lệnh sau trong một cửa sổ PowerShell khác, dùng cùng môi trường Python.

```powershell
python -m essay_scoring predict --essay-set 1 --run-dir outputs/set-1/ridge-v2 --essay-file docs/acceptance/t10/essay-short.txt
python -m essay_scoring predict --essay-set 1 --run-dir outputs/set-1/ridge-v2 --essay-file docs/acceptance/t10/essay-long.txt
```
