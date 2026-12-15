"""Regression checks for the education demo and experiment runner."""

import json

import gradio as gr
import pandas as pd
import pytest

from demo.education_ui import MODES, batch, compare
from scripts import run_education
from scripts.check_education import text_keys


def test_punctuation_only_affects_relaxed_overlap():
    exact, relaxed = text_keys(pd.Series(["  BÀI   khó. ", "bài khó", "ba\u0300i khó"]))
    assert exact.tolist() == ["bài khó.", "bài khó", "bài khó"]
    assert relaxed.nunique() == 1


def test_batch_reports_input_row(tmp_path):
    path = tmp_path / "comments.csv"
    pd.DataFrame({"text": ["Bài khó.", "   "]}).to_csv(path, index=False)
    with pytest.raises(gr.Error, match="Dòng 3"):
        batch(path, "uit", next(iter(MODES)))


def test_comparison_rejects_unknown_model():
    with pytest.raises(gr.Error, match="mô hình"):
        compare("Bài khó.", ["unknown"], next(iter(MODES)))


@pytest.mark.parametrize("missing", ["weights", "source", "invalid_json", None])
def test_reuse_requires_checkpoint_and_both_test_sources(tmp_path, monkeypatch, missing):
    monkeypatch.setattr(run_education, "ROOT", tmp_path)
    folder = tmp_path / "mmbert"
    folder.mkdir()
    if missing != "weights":
        (folder / "best.pt").write_bytes(b"checkpoint")
    metrics = folder / "metrics.json"
    epoch = {"uit": {"macro avg": {"f1-score": 0.8}}, "neu": {"macro avg": {"f1-score": 0.7}}}
    complete = {"epochs": [epoch], "best_epoch": 1, "test": epoch}
    initial = dict(complete, test={"uit": epoch["uit"]}) if missing == "source" else complete
    metrics.write_text("{" if missing == "invalid_json" else json.dumps(initial))
    calls = []

    def train(command, **kwargs):
        calls.append(command)
        metrics.write_text(json.dumps(complete))

    monkeypatch.setattr(run_education.subprocess, "run", train)
    assert run_education.run("mmbert", "mmbert", []) == pytest.approx(0.75)
    assert len(calls) == int(missing is not None)
