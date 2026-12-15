"""Load one local education checkpoint at a time and preserve input order."""
import gc
import json
from pathlib import Path
from types import SimpleNamespace

import joblib
import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer

from scripts.train_education import Encoder, QwenClassifier, make_loader
from scripts.train_gte import embeddings
from src.models.tfidf_baseline import ROOT

REPORTS = ROOT / "reports/experiments"
MODELS = {"mmBERT · đa nhiệm": "mmbert-topics", "mmBERT": "mmbert",
          "PhoBERT · UIT + NEU": "phobert-from-uit", "ViSoBERT": "visobert",
          "Qwen3 · LoRA": "qwen-lora", "GTE + LR": "gte-education",
          "TF-IDF + LR": "tfidf-education"}


class Predictor:
    def __init__(self, name, device=None):
        if name not in MODELS.values():
            raise ValueError("Cấu hình chưa được hỗ trợ")
        self.name = name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        folder = REPORTS / name
        if name in ("tfidf-education", "gte-education"):
            self.lr = joblib.load(folder / "classifier.joblib")
            if name == "tfidf-education":
                self.features = joblib.load(folder / "features.joblib")
            else:
                path = ROOT / ".cache/gte"
                self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
                self.model = AutoModel.from_pretrained(
                    path, dtype=torch.float32, local_files_only=True
                ).to(self.device).eval()
            return
        self.args = SimpleNamespace(**json.loads((folder / "metrics.json").read_text())["config"])
        self.args.dictionary = None
        if self.args.model == "phobert":
            from demo.phobert_inference import PhoBERTInference
            previous = PhoBERTInference(ROOT / "checkpoints/best_phobert/model.pt")
            self.tokenizer = previous.tokenizer
            previous.model.requires_grad_(True)
            model = Encoder(None, {}, previous.model)
        else:
            path = ROOT / ".cache" / Path(self.args.backbone).name
            self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
            if self.args.model == "qwen":
                self.tokenizer.padding_side = "left"
                model = QwenClassifier(path, self.tokenizer, self.device)
            else:
                model = Encoder(path, {"uit": 4, "neu": 10} if self.args.multitask else {})
                if self.args.freeze_embeddings:
                    model.backbone.get_input_embeddings().requires_grad_(False)
        state = torch.load(folder / "best.pt", map_location="cpu", weights_only=True, mmap=True)
        required = {k for k, p in model.named_parameters() if p.requires_grad}
        if set(state) != required:
            raise ValueError(f"Checkpoint không khớp với mô hình {name}")
        model.load_state_dict(state, strict=False)
        self.model = model.requires_grad_(False).to(self.device).eval()

    @torch.inference_mode()
    def predict(self, texts, topic_source="uit"):
        if self.name == "tfidf-education":
            return self.lr.predict_proba(self.features.transform(texts)), None
        if self.name == "gte-education":
            return self.lr.predict_proba(embeddings(texts, self.model, self.tokenizer, 16)), None
        # The training loader length-sorts batches. Carry row indices through its label field.
        frame = pd.DataFrame(dict(text=texts, label=range(len(texts)), topic=0, source=topic_source))
        scores = np.empty((len(texts), 3))
        topics = np.empty(len(texts), dtype=int) if self.args.multitask else None
        for inputs, rows, _, _ in make_loader(frame, self.tokenizer, self.args):
            logits, heads = self.model(inputs.to(self.device))
            scores[rows.numpy()] = logits.float().softmax(-1).cpu().numpy()
            if topics is not None:
                topics[rows.numpy()] = heads[topic_source].argmax(-1).cpu().numpy()
        return scores, topics


_current = None


def get_predictor(name):
    global _current
    if _current is None or _current.name != name:
        _current = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        _current = Predictor(name)
    return _current
