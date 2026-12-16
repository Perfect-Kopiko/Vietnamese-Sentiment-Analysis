# Phân tích cảm xúc phản hồi sinh viên tiếng Việt

Dự án phân loại phản hồi thành tiêu cực, trung tính và tích cực. UIT-VSFC gồm ý kiến khảo sát lớp học, còn NEU-ESC gồm bài viết trên diễn đàn đại học. Sau khi loại nhãn Toxic của NEU và xử lý trùng lặp giữa các tập, còn **48.296 câu** gồm 33.889 câu huấn luyện, 4.803 câu validation và 9.604 câu test. ViLexNorm được dùng riêng cho chuẩn hóa văn bản.

## Kết quả phục vụ báo cáo

Có thể đọc [notebook đã chạy](notebooks/04_education_results.ipynb), [bản thảo Word](reports/experiments/Bao_cao.docx) và [slide](reports/experiments/Thuyet_trinh.pptx) ngay sau khi clone. Số liệu dưới đây lấy từ [test_scores.csv](reports/experiments/test_scores.csv). Mỗi cột là Macro-F1 trên tập test của một nguồn.

| Cấu hình | UIT (3.166 câu) | NEU (6.438 câu) |
|---|---:|---:|
| TF-IDF + Logistic Regression | 69,23% | 66,36% |
| GTE + Logistic Regression | 73,30% | 64,98% |
| ViSoBERT | 74,41% | 69,79% |
| Qwen3-1.7B + LoRA | 78,95% | 71,42% |
| mmBERT | 80,19% | 71,92% |
| mmBERT đa nhiệm | 80,06% | 73,27% |
| PhoBERT huấn luyện tiếp | 81,23% | 73,92% |

PhoBERT đạt điểm cao nhất trong bảy cấu hình và đã được tinh chỉnh trên UIT trước khi học tiếp. Các cấu hình khác nhau về lịch sử huấn luyện và ngân sách tính toán, nên chưa thể kết luận kiến trúc nào tốt nhất.

**Học thêm chủ đề có giúp phân loại cảm xúc?** So với mmBERT đơn nhiệm, Macro-F1 trên NEU tăng 1,35 điểm phần trăm (khoảng tin cậy bootstrap 95% từ +0,17 đến +2,58). Trên UIT, chênh lệch là −0,13 điểm (từ −2,01 đến +1,63). Khoảng trên UIT chứa 0, nên chưa đủ bằng chứng kết luận hiệu quả giảm. [Kết quả bootstrap ghép cặp](reports/experiments/audit/paired.csv) đo độ bất định theo mẫu test của hai checkpoint đã chọn.

**Kiểm tra trùng lặp.** Khi bỏ thêm dấu câu và ký hiệu, 53 câu test UIT khớp với train hoặc validation. Sau khi loại các câu này, Macro-F1 của mmBERT đa nhiệm là 79,96% trên UIT và 73,27% trên NEU. [Bảng kiểm tra](reports/experiments/audit/overlap_sensitivity.csv) tách riêng phép thử này khỏi kết quả chính.

- [Phân bố nhãn](reports/experiments/eda.csv) và [thử nghiệm chuyển nguồn](reports/experiments/cross_domain.csv)
- [Hướng dẫn tái lập thí nghiệm](reports/experiments/README.md) và [biểu đồ](reports/experiments/figures/)
- [Thí nghiệm ban đầu chỉ dùng UIT-VSFC](reports/uit_baseline.md), gồm BiLSTM và các thử nghiệm nhiễu văn bản

## Kiểm tra số liệu sau khi clone

Từ thư mục gốc, chạy trong PowerShell với Python 3.12. Cài thư viện cần mạng. Lệnh cuối đối chiếu 14 dòng kết quả với các tệp metrics.json và kiểm tra hai ma trận nhầm lẫn. Nếu chưa có dữ liệu gốc đã xử lý, chương trình bỏ qua kiểm tra trùng lặp.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-education.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m scripts.check_education
```

## Chạy demo

Git không chứa trọng số. Giải nén `Weights.zip` (ZIP64, 8,72 GB) vào thư mục đã clone hoặc thư mục giải nén `Project.zip`. Kiểm tra `weights.sha256`, `.cache`, `checkpoints` và `reports` cùng cấp với README này. Trên Windows nên dùng đường dẫn ngắn như `C:\VSA`.

```powershell
$env:HF_HUB_OFFLINE = "1"
.\.venv\Scripts\python.exe -m demo.app
```

Mở [demo cục bộ](http://127.0.0.1:7860). Tab **Mô hình mở rộng** so sánh các cấu hình trên cùng câu. Tab **Phân tích hàng loạt** nhận CSV UTF-8 hoặc XLSX có cột `text`. Chọn UIT hoặc NEU để dùng đúng bộ nhãn chủ đề.

Để chạy đầy đủ kiểm thử tích hợp, cần trọng số và dữ liệu UIT gốc. Trong phiên PowerShell có mạng, tắt chế độ ngoại tuyến nếu đã bật, rồi chạy các lệnh sau.

```powershell
Remove-Item Env:HF_HUB_OFFLINE -ErrorAction SilentlyContinue
.\.venv\Scripts\python.exe data/download_data.py
.\.venv\Scripts\python.exe -m pytest -q
```

NEU-ESC cần quyền truy cập riêng khi tái huấn luyện. Demo có thể chạy ngoại tuyến mà không cần tải hai tập dữ liệu.

## Sử dụng AI

AI hỗ trợ đề xuất thí nghiệm, viết mã, chạy huấn luyện, tổng hợp kết quả và soạn bản thảo. Các quy tắc chuẩn hóa theo ngữ cảnh do AI đề xuất được đánh giá riêng trong [thử nghiệm chuẩn hóa](reports/experiments/audit/ablation.csv).
