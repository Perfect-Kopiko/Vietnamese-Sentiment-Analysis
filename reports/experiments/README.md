# Thí nghiệm cảm xúc trên UIT-VSFC và NEU-ESC

Chạy từ thư mục gốc với các gói trong `requirements-education.txt` và bản PyTorch có CUDA cho GPU. Tài khoản Hugging Face cần quyền đọc NEU-ESC. Lượt PhoBERT bắt đầu từ checkpoint đã học UIT, được cung cấp riêng trong `Weights.zip` tại `checkpoints/best_phobert/`. Git không chứa checkpoint này.

Các lệnh huấn luyện bên dưới ghi đè kết quả cùng tên. Dùng một bản sao riêng để chạy lại. Để đối chiếu số liệu đã công bố mà không huấn luyện, chỉ cần chạy `python -m scripts.check_education`.

```powershell
python -m data.prepare_education --neu-revision daf543ad1992153cd2be9fec3cb59aa0fc714147
hf download Alibaba-NLP/gte-multilingual-base --revision 6dde5e2ebcac02a5459a3cf310346901fa1dc8ff --local-dir .cache/gte
hf download uitnlp/visobert --revision 80164d176be1df83c1c6ded102ae222efa10d6fb --local-dir .cache/visobert
hf download jhu-clsp/mmBERT-base --revision c5955035435e2bf121cde7f3c8863ef52ff35d82 --local-dir .cache/mmBERT-base
hf download Qwen/Qwen3-1.7B --revision 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e --local-dir .cache/Qwen3-1.7B
python -m scripts.train_gte --model tfidf --data data/processed/education --output reports/experiments/tfidf-education --test
python -m scripts.compare_dictionary
python -m scripts.train_gte --model .cache/gte --data data/processed/education --output reports/experiments/gte-education --learning-curve --test
python -m scripts.run_education --retrain
```

Tệp `data/processed/education/manifest.json` ghi phiên bản nguồn, mã băm và số dòng theo split. Mã cảm xúc chung là 0 tiêu cực, 1 trung tính, 2 tích cực. Khi ghép, các dòng NEU có nhãn Toxic được loại. Bộ chuẩn bị đối chiếu văn bản sau khi chuẩn hóa Unicode, khoảng trắng và chữ hoa, ưu tiên giữ bản ở test rồi validation nếu cùng câu xuất hiện giữa các split.

GTE dùng vector CLS chuẩn hóa L2 và logistic regression có trọng số lớp. Các nhóm NEU 5.000 và 10.000 câu lồng nhau, lấy mẫu phân tầng theo cảm xúc với seed 42. Điểm đường cong được tính trên validation UIT. Các encoder dùng cross-entropy, Qwen dùng LoRA và so sánh xác suất ba chữ số ở vị trí trả lời đầu tiên. Điểm zero-shot của Qwen được đo trước bước cập nhật trọng số. Chọn epoch theo trung bình Macro-F1 của hai nguồn validation, báo điểm từng nguồn riêng. Tùy chọn `--test` đánh giá checkpoint đã chọn.

`scripts.run_education` chạy ViSoBERT, mmBERT, phiên bản đa nhiệm của encoder thắng trên validation, PhoBERT và Qwen. Mỗi encoder chạy 3 epoch. mmBERT cố định embedding đầu vào để vừa GPU 6 GB. Mỗi nguồn có một đầu ra chủ đề riêng (4 và 10 lớp), hệ số loss phụ 0,3. Qwen chạy 1 epoch LoRA, batch 4. Mỗi lượt lưu phần trọng số được huấn luyện trong `best.pt` và kết quả trong `metrics.json`. Để chạy lại riêng một cấu hình, dùng `python -m scripts.train_education` với tham số trong mục config của báo cáo và thư mục output mới.

Lượt GTE với 5.000 câu NEU bổ sung đạt Macro-F1 validation UIT 77,00%, 76,76% và 75,90% với seed lấy mẫu 7, 42 và 123. Cả ba lượt dùng lại cùng vector đã trích xuất. Mức 0 câu đạt 75,97% và mức 22.463 câu đạt 74,58%. Lượt GTE ban đầu trong `gte-uit` mã hóa riêng trên UIT và có kết quả hơi khác ở cùng mốc 0. Khi đọc đường cong, dùng cùng nguồn vector cho mọi mức. Thêm `--seed 7` hoặc `--seed 123` vào lệnh GTE với thư mục output riêng để lặp lại.

Trong thí nghiệm TF-IDF, `scripts.compare_dictionary` chỉ thay đổi từ điển lúc suy luận. Bảng `data/processed/tfidf_validation_changes.csv` lưu cục bộ 46 trường hợp đổi dự đoán. Dùng `--dictionary` và `--output` riêng để kiểm tra bộ quy tắc đã được người đọc rà soát.

Lệnh `--retrain` thay thế checkpoint và báo cáo. Dùng một bản sao để tái lập. Bỏ cờ này khi muốn dùng lại các lượt đã có cả checkpoint và kết quả test.

## Thực nghiệm bổ sung

Chạy `python -m scripts.check_education --sensitivity` sau khi chuẩn bị dữ liệu và checkpoint. Kiểm tra NFC, khoảng trắng và chữ hoa cho 0 nội dung trùng giữa các split. Khi bỏ thêm dấu câu và ký hiệu, train và validation có 27 khóa chung, train và test có 46, validation và test có 7. Loại 53 dòng test UIT trùng với train hoặc validation theo phép kiểm tra mở rộng, Macro-F1 của mmBERT đa nhiệm còn 79,96% trên 3.113 câu. NEU giữ nguyên 73,27%. Các điểm chính vẫn dùng split gốc. Kiểm tra này chưa đánh giá đầy đủ các câu diễn đạt lại hoặc dữ liệu tiền huấn luyện.

Để tái tạo biểu đồ, chạy cả hai seed GTE bổ sung trước khi gọi `scripts.education_figures`. Thư mục đầu ra theo mẫu `reports/experiments/gte-seed-7` và `reports/experiments/gte-seed-123`.

```powershell
python -m scripts.analyze_education
python -m scripts.audit_models --detailed
python -m scripts.audit_models
foreach ($trial in @("0.1-42","0.5-42","1.0-42","0.3-7","0.3-123")) {
    $weight,$seedValue = $trial.Split("-")
    python -m scripts.train_education mmbert --backbone .cache/mmBERT-base --batch-size 16 --freeze-embeddings --multitask --topic-weight $weight --seed $seedValue --output "reports/experiments/topics-$trial"
}
foreach ($seedValue in 7,123) {
    python -m scripts.train_gte --model .cache/gte --data data/processed/education --output "reports/experiments/gte-seed-$seedValue" --learning-curve --seed $seedValue
}
python -m scripts.education_figures
```

Phép thử chuyển nguồn dùng TF-IDF tách từ, Logistic Regression C=1 và trọng số lớp cân bằng. Từ điển mở rộng sử dụng các cặp trong ViLexNorm train có ít nhất 15 lượt căn chỉnh, chiếm từ 90% các ứng viên đã lọc của từ đó. Quy tắc ngữ cảnh trong `src/preprocessing/context_rules.py` do AI đề xuất. Các phép thử chuẩn hóa giữ cố định mô hình và thay đầu vào ở bước suy luận. So sánh hai cấu hình mmBERT bằng bootstrap ghép cặp 2.000 lần theo từng nguồn. Ngưỡng rà soát là phân vị 20% của xác suất lớn nhất trên validation từng nguồn.

### Tạo bảng rà soát nội bộ

Bảng 50 câu UIT và ghi chú cá nhân được lưu cục bộ, không đưa lên Git. Lệnh sau giữ nguyên bảng nếu đã có. Bảng ứng viên từ điển và kết quả thống kê tổng hợp vẫn có trong repo.

```powershell
python data/download_data.py
git clone https://github.com/ngxtnhi/ViLexNorm.git .cache/ViLexNorm
git -C .cache/ViLexNorm checkout 1070c6b9b00830fad278f48d9797df9ae1c942ac
python -m scripts.review_normalization
```

Trong `reports/normalization/validation_review.csv`, hai dự đoán dùng cùng checkpoint PhoBERT của repo. Cả hai đều chạy bước làm sạch và dùng cùng cách tách từ, chỉ thay đổi việc áp dụng từ điển lúc suy luận. Cột `validation_row` là chỉ số dòng tính từ 0 trong dữ liệu validation. Bảng ứng viên ViLexNorm đếm các thay đổi khớp theo chuỗi token từ split train, giữ ứng viên xuất hiện ít nhất ba lần. Cần đọc ngữ cảnh trước khi đưa một ứng viên vào từ điển.
