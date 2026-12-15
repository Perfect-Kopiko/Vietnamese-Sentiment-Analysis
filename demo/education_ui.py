"""Gradio controls for the combined education experiments."""
import html
import tempfile
from pathlib import Path

import gradio as gr
import numpy as np
import pandas as pd

from demo.education import MODELS, REPORTS, get_predictor
from demo.inference_pipeline import MAX_TEXT_LENGTH
from src.models.tfidf_baseline import LABELS
from src.preprocessing.context_rules import normalize

TOPICS = {
    "uit": ["Giảng viên", "Chương trình đào tạo", "Cơ sở vật chất", "Khác"],
    "neu": ["Spam", "Tin tức", "Học tập", "Khác", "Dịch vụ", "Việc làm",
            "Cá nhân", "Xã hội", "Hỗ trợ và chia sẻ", "Câu lạc bộ và sự kiện"],
}
MODES = {"Câu gốc": "raw", "Từ điển cũ": "dictionary", "ViLexNorm mở rộng": "expanded",
         "Theo ngữ cảnh": "context"}


def checked(text, row=None):
    if not isinstance(text, str) or not text.strip() or len(text) > MAX_TEXT_LENGTH:
        location = f"Dòng {row}. " if row is not None else ""
        raise gr.Error(f"{location}Nhập từ 1 đến {MAX_TEXT_LENGTH} ký tự có nội dung.")
    return text.strip()


def predictor(name):
    try:
        return get_predictor(MODELS[name])
    except (FileNotFoundError, OSError, ImportError, ValueError) as exc:
        raise gr.Error(f"Không nạp được {name}. Kiểm tra trọng số và requirements-education.txt.") from exc


def compare(text, names, mode):
    if mode not in MODES:
        raise gr.Error("Chọn cách chuẩn hóa hợp lệ.")
    if not names or any(name not in MODELS for name in names):
        raise gr.Error("Chọn ít nhất một mô hình trong danh sách.")
    text = normalize(checked(text), MODES[mode])
    words = text.split()
    variants = [" ".join(words[:i] + words[i + 1:]) for i in range(min(len(words), 24))] if len(words) > 1 else []
    rows = []
    for i, name in enumerate(names):
        inputs = [text, *variants] if i == 0 else [text]
        probabilities, _ = predictor(name).predict(inputs)
        best = int(probabilities[0].argmax())
        rows.append([name, LABELS[best], *[round(float(p) * 100, 2) for p in probabilities[0]]])
        if i == 0:
            change = probabilities[0, best] - probabilities[1:, best]
            impacts = [[words[j], int(j + 1), round(float(change[j]) * 100, 2)]
                       for j in np.argsort(-np.abs(change))[:6]]
    return rows, html.escape(text), impacts


def batch(path, source, mode):
    if not path:
        raise gr.Error("Chọn tệp dữ liệu.")
    try:
        frame = (pd.read_excel(path, keep_default_na=False) if Path(path).suffix.lower() == ".xlsx"
                 else pd.read_csv(path, keep_default_na=False, skip_blank_lines=False, encoding="utf-8-sig"))
    except Exception as exc:
        raise gr.Error("Không đọc được tệp CSV UTF-8 hoặc Excel.") from exc
    if "text" not in frame or frame.empty:
        raise gr.Error("Tệp cần ít nhất một dòng và cột text.")
    if source not in TOPICS or mode not in MODES:
        raise gr.Error("Chọn nguồn và cách chuẩn hóa hợp lệ.")
    texts = [normalize(checked(value, row), MODES[mode])
             for row, value in enumerate(frame.text, start=2)]
    scores, topics = predictor("mmBERT · đa nhiệm").predict(texts, source)
    confidence = scores.max(1)
    result = pd.DataFrame({"text": frame.text, "input": texts,
                           "topic": [TOPICS[source][idx] for idx in topics],
                           "sentiment": [LABELS[idx] for idx in scores.argmax(1)],
                           "confidence": confidence.round(4)})
    threshold_path = REPORTS / "audit/thresholds.csv"
    if threshold_path.exists() and MODES[mode] == "raw":
        thresholds = pd.read_csv(threshold_path).set_index("source")
        result["review"] = confidence < thresholds.loc[source, "threshold"]
    dashboard = pd.crosstab(result.topic, result.sentiment).reindex(columns=LABELS.values(), fill_value=0)
    dashboard["Tổng"] = dashboard.sum(axis=1)
    dashboard["Tích cực (%)"] = (dashboard["Tích cực"] * 100 / dashboard["Tổng"]).round(1)
    with tempfile.NamedTemporaryFile(suffix=".csv", delete=False) as output:
        filename = output.name
    for column in ("text", "input"):
        result[column] = result[column].map(lambda t: "'" + t if t.lstrip().startswith(("=", "+", "-", "@")) else t)
    result.to_csv(filename, index=False, encoding="utf-8-sig")
    return dashboard.reset_index(), result.head(100), filename


def add_education(text):
    with gr.Tab("Mô hình mở rộng"):
        gr.Markdown("Dùng câu ở ô nhập phía trên. Các mô hình được nạp lần lượt.")
        names = gr.Dropdown(list(MODELS), multiselect=True, value=list(MODELS)[:2], label="Mô hình")
        mode = gr.Radio(list(MODES), value="Câu gốc", label="Chuẩn hóa")
        run = gr.Button("Phân tích câu", variant="primary")
        results = gr.Dataframe(headers=["Mô hình", "Dự đoán", "Tiêu cực (%)", "Trung tính (%)", "Tích cực (%)"],
                               interactive=False)
        processed = gr.HTML(label="Nội dung sau xử lý", container=True, show_label=True)
        gr.Markdown("**Ảnh hưởng khi bỏ từng từ** · Mô hình đầu tiên, tối đa 24 từ đầu. Giá trị dương cho biết xác suất nhãn dự đoán giảm khi bỏ từ.")
        effects = gr.Dataframe(headers=["Từ", "Vị trí", "Mức giảm (điểm %)"], interactive=False)
        run.click(compare, [text, names, mode], [results, processed, effects], api_name="education_compare",
                  api_visibility="private", concurrency_id="education", concurrency_limit=1)
    with gr.Tab("Phân tích hàng loạt"):
        gr.Markdown("mmBERT đa nhiệm · Tải tệp có cột **text**. Chọn bộ chủ đề gần với nguồn phản hồi. Với câu gốc, cột **review** đánh dấu dự đoán dưới ngưỡng xác định từ validation.")
        upload = gr.File(file_types=[".csv", ".xlsx"], label="Phản hồi sinh viên")
        source = gr.Radio([("Khảo sát UIT", "uit"), ("Diễn đàn NEU", "neu")], value="uit", label="Bộ chủ đề")
        mode = gr.Radio(list(MODES), value="Câu gốc", label="Chuẩn hóa hàng loạt")
        run = gr.Button("Tổng hợp phản hồi", variant="primary")
        summary = gr.Dataframe(label="Cảm xúc theo chủ đề dự đoán", interactive=False)
        preview = gr.Dataframe(label="100 dòng đầu", interactive=False)
        export = gr.File(label="Tải toàn bộ kết quả CSV")
        run.click(batch, [upload, source, mode], [summary, preview, export],
                  api_visibility="private", concurrency_id="education", concurrency_limit=1)
