"""Train an encoder or a constrained Qwen classifier on the prepared education splits."""

import argparse
import json
import random
import time
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import classification_report
from torch import nn
from torch.utils.data import DataLoader
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer, set_seed

from src.preprocessing import NoiseNormalizer

BACKBONES = {"phobert": "vinai/phobert-base-v2", "visobert": "uitnlp/visobert",
             "mmbert": "jhu-clsp/mmBERT-base", "qwen": "Qwen/Qwen3-1.7B"}


class Encoder(nn.Module):
    def __init__(self, path, topics, previous=None):
        super().__init__()
        self.backbone = previous.backbone if previous else AutoModel.from_pretrained(path)
        width = self.backbone.config.hidden_size
        self.dropout = previous.dropout if previous else nn.Dropout(0.1)
        self.sentiment = previous.classifier if previous else nn.Linear(width, 3)
        self.topics = nn.ModuleDict({s: nn.Linear(width, n) for s, n in topics.items()})

    def forward(self, inputs):
        hidden = self.backbone(**inputs).last_hidden_state
        if getattr(self.backbone.config, "classifier_pooling", "cls") == "mean":
            mask = inputs["attention_mask"].unsqueeze(-1)
            pooled = (hidden * mask).sum(1) / mask.sum(1).clamp_min(1)
        else:
            pooled = hidden[:, 0]
        cls = self.dropout(pooled)
        return self.sentiment(cls), {s: head(cls) for s, head in self.topics.items()}


class QwenClassifier(nn.Module):
    def __init__(self, path, tokenizer, device):
        super().__init__()
        from peft import LoraConfig, get_peft_model

        base = AutoModelForCausalLM.from_pretrained(
            path, dtype=torch.bfloat16 if device == "cuda" else torch.float32)
        base.config.use_cache = False
        self.backbone = get_peft_model(base, LoraConfig(task_type="CAUSAL_LM", r=8,
            lora_alpha=16, target_modules=["q_proj", "v_proj"], lora_dropout=0.05))
        label_tokens = [tokenizer.encode(str(i), add_special_tokens=False) for i in range(3)]
        if any(len(ids) != 1 for ids in label_tokens):
            raise ValueError("Expected single-token sentiment codes")
        self.label_ids = [ids[0] for ids in label_tokens]

    def forward(self, inputs):
        scores = self.backbone(**inputs, logits_to_keep=1).logits[:, -1, self.label_ids]
        return scores.float(), {}


def make_loader(frame, tokenizer, args, shuffle=False):
    normalizer = NoiseNormalizer(args.dictionary) if args.dictionary else None
    texts = frame.text.tolist()
    if normalizer and not normalizer.teencode_dict:
        raise ValueError(f"Empty dictionary: {args.dictionary}")
    if args.model == "phobert":
        from src.preprocessing import clean_text, VietnameseWordSegmenter
        segmenter = VietnameseWordSegmenter(enabled=True)
        texts = [clean_text(t) for t in texts]
    if normalizer:
        texts = [normalizer.normalize(text) for text in texts]
    if args.model == "phobert":
        texts = [segmenter.segment(t) for t in texts]
    tokens = tokenizer(texts, truncation=True, max_length=128, return_token_type_ids=False)
    ids = tokens["input_ids"]
    if args.model == "qwen":
        instruction = "Phân loại cảm xúc. Trả một chữ số: 0 tiêu cực, 1 trung tính, 2 tích cực."
        ids = [tokenizer.apply_chat_template(
            [{"role": "system", "content": instruction},
             {"role": "user", "content": tokenizer.decode(item, skip_special_tokens=True)}],
            tokenize=True, add_generation_prompt=True, enable_thinking=False,
            return_dict=False) for item in ids]
    rows = list(zip(ids, frame.label, frame.topic, frame.source))
    if shuffle:
        random.shuffle(rows)
    rows.sort(key=lambda row: len(row[0]))
    batches = [rows[i:i + args.batch_size] for i in range(0, len(rows), args.batch_size)]

    def collate(batch):
        input_ids, labels, topics, sources = zip(*batch)
        inputs = tokenizer.pad({"input_ids": list(input_ids)}, return_tensors="pt")
        return inputs, torch.tensor(labels, dtype=torch.long), torch.tensor(topics, dtype=torch.long), list(sources)

    return DataLoader(batches, batch_size=None, shuffle=shuffle, collate_fn=collate)


@torch.inference_mode()
def evaluate(model, loaders, device):
    model.eval()
    scores = {}
    for source, loader in loaders.items():
        start = time.perf_counter()
        targets, predictions = [], []
        for inputs, labels, _, _ in loader:
            logits, _ = model(inputs.to(device))
            predictions.extend(logits.argmax(-1).cpu().tolist())
            targets.extend(labels.tolist())
        scores[source] = classification_report(targets, predictions, labels=[0, 1, 2],
                                               output_dict=True, zero_division=0)
        scores[source]["seconds"] = time.perf_counter() - start
    return scores


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=BACKBONES)
    parser.add_argument("--backbone")
    parser.add_argument("--resume-uit", type=Path, help="Start from the local UIT PhoBERT checkpoint")
    parser.add_argument("--data", type=Path, default=Path("data/processed/education"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dictionary", type=Path)
    parser.add_argument("--multitask", action="store_true")
    parser.add_argument("--topic-weight", type=float, default=0.3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--freeze-embeddings", action="store_true")
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float)
    args = parser.parse_args()
    if args.model == "qwen" and args.multitask:
        parser.error("--multitask requires an encoder")
    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    path = args.backbone or BACKBONES[args.model]
    previous = None
    if args.resume_uit:
        if args.model != "phobert" or args.backbone:
            parser.error("--resume-uit requires phobert and replaces --backbone")
        from demo.phobert_inference import PhoBERTInference
        previous = PhoBERTInference(args.resume_uit)
        tokenizer = previous.tokenizer
        previous.model.requires_grad_(True)
    else:
        tokenizer = AutoTokenizer.from_pretrained(path)
    train = pd.read_csv(args.data / "train.csv")
    if args.model == "qwen":
        tokenizer.padding_side = "left"
        model = QwenClassifier(path, tokenizer, device)
    else:
        topics = {"uit": 4, "neu": 10} if args.multitask else {}
        model = Encoder(path, topics, previous.model if previous else None)
        if args.freeze_embeddings:
            model.backbone.get_input_embeddings().requires_grad_(False)
    model.to(device)
    training = make_loader(train, tokenizer, args, shuffle=True)

    def loaders(split):
        frame = pd.read_csv(args.data / f"{split}.csv")
        return {s: make_loader(group, tokenizer, args) for s, group in frame.groupby("source")}

    validation = loaders("validation")
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), fused=device == "cuda",
                                  lr=args.lr or (1e-4 if args.model == "qwen" else 2e-5))
    args.output.mkdir(parents=True, exist_ok=True)
    checkpoint = args.output / "best.pt"
    history = {"config": vars(args), "device": device, "epochs": []}
    if args.model == "qwen":
        history["zero_shot"] = evaluate(model, validation, device)
        (args.output / "metrics.json").write_text(json.dumps(history, indent=2, default=str))
    best = -1
    for epoch in range(args.epochs):
        model.train()
        for step, (inputs, labels, topics, sources) in enumerate(training, 1):
            optimizer.zero_grad(set_to_none=True)
            labels = labels.to(device)
            with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
                scores, heads = model(inputs.to(device))
                loss = F.cross_entropy(scores, labels)
                # Topic IDs are local to each corpus. Weight each head by its share of the batch.
                for source, logits in heads.items():
                    idx = [i for i, name in enumerate(sources) if name == source]
                    if idx:
                        loss += args.topic_weight * len(idx) / len(labels) * F.cross_entropy(
                            logits[idx], topics[idx].to(device))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            if step == 1 or step % 200 == 0:
                print(f"epoch {epoch+1} step {step}/{len(training)} loss {loss.item():.4f}", flush=True)
        scores = evaluate(model, validation, device)
        score = sum(m["macro avg"]["f1-score"] for m in scores.values()) / len(scores)
        history["epochs"].append(scores)
        print(f"epoch {epoch+1}: validation mean macro-F1 {score:.4f}", flush=True)
        if score > best:
            best = score
            history["best_epoch"] = epoch + 1
            torch.save({k: p.detach().cpu() for k, p in model.named_parameters() if p.requires_grad},
                       checkpoint.with_suffix(".tmp"))
            checkpoint.with_suffix(".tmp").replace(checkpoint)
        (args.output / "metrics.json").write_text(json.dumps(history, indent=2, default=str))
    if args.test:
        model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True), strict=False)
        history["test"] = evaluate(model, loaders("test"), device)
        (args.output / "metrics.json").write_text(json.dumps(history, indent=2, default=str))


if __name__ == "__main__":
    main()
