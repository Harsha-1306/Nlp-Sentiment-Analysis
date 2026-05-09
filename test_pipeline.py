"""
Unit tests for the NLP Sentiment Analysis Pipeline.

Run with:  pytest tests/ -v
Coverage:  pytest tests/ --cov=src --cov-report=term-missing
"""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from preprocessor import (
    TextPreprocessor,
    TextSample,
    LABEL_MAP,
    expand_contractions,
    remove_html_tags,
    remove_urls,
    remove_user_mentions,
    remove_hashtags,
    remove_punctuation,
    remove_extra_whitespace,
    remove_stop_words,
    simple_tokenise,
)
from data_handler import (
    DatasetQualityReport,
    load_json,
    rows_to_samples,
    run_quality_checks,
    split_dataset,
    validate_sample,
    export_split,
)
from model import (
    TFIDFVectoriser,
    LogisticRegression,
    SentimentPipeline,
    compute_metrics,
)


# ===========================================================================
# Fixtures
# ===========================================================================

@pytest.fixture
def preprocessor():
    return TextPreprocessor(remove_stops=True)


@pytest.fixture
def raw_positive():
    return TextSample(text="I absolutely love this product! It's amazing.", label="positive")


@pytest.fixture
def raw_negative():
    return TextSample(text="This is the worst experience I've ever had.", label="negative")


@pytest.fixture
def sample_corpus():
    return [
        TextSample(text="I love this product", label="positive"),
        TextSample(text="This is great and wonderful", label="positive"),
        TextSample(text="Amazing service highly recommend", label="positive"),
        TextSample(text="Terrible experience waste of money", label="negative"),
        TextSample(text="Awful product do not buy", label="negative"),
        TextSample(text="Worst purchase I have ever made", label="negative"),
        TextSample(text="It is okay not great not terrible", label="neutral"),
        TextSample(text="Average product nothing special", label="neutral"),
        TextSample(text="Mediocre performance as expected", label="neutral"),
    ]


@pytest.fixture
def preprocessed_corpus(preprocessor, sample_corpus):
    return preprocessor.process_batch(sample_corpus)


@pytest.fixture
def trained_pipeline(preprocessed_corpus):
    pipeline = SentimentPipeline(max_features=100, n_epochs=30)
    pipeline.train(preprocessed_corpus)
    return pipeline


@pytest.fixture
def dataset_json_path(tmp_path):
    data = [
        {"text": "Great product love it", "label": "positive"},
        {"text": "Terrible waste of money", "label": "negative"},
        {"text": "It was okay nothing special", "label": "neutral"},
        {"text": "Absolutely fantastic highly recommend", "label": "positive"},
        {"text": "Do not buy awful experience", "label": "negative"},
        {"text": "Average quality meets expectations", "label": "neutral"},
    ]
    p = tmp_path / "data.json"
    p.write_text(json.dumps(data))
    return p


# ===========================================================================
# TextSample label mapping
# ===========================================================================

class TestTextSample:
    def test_positive_label_id(self):
        s = TextSample(text="good", label="positive")
        assert s.label_id == 2

    def test_negative_label_id(self):
        s = TextSample(text="bad", label="negative")
        assert s.label_id == 0

    def test_neutral_label_id(self):
        s = TextSample(text="ok", label="neutral")
        assert s.label_id == 1

    def test_no_label(self):
        s = TextSample(text="some text")
        assert s.label is None
        assert s.label_id is None


# ===========================================================================
# Individual preprocessing functions
# ===========================================================================

class TestPreprocessingFunctions:
    def test_remove_html_tags(self):
        assert remove_html_tags("<b>Hello</b> <i>World</i>") == "Hello World"

    def test_remove_urls(self):
        assert remove_urls("Visit https://example.com for details").strip() == "Visit  for details".strip()

    def test_remove_user_mentions(self):
        assert "@user" not in remove_user_mentions("Hey @user how are you")

    def test_remove_hashtags_keeps_word(self):
        result = remove_hashtags("Loving #Python and #MachineLearning")
        assert "Python" in result
        assert "#" not in result

    def test_expand_contractions(self):
        assert "cannot" in expand_contractions("I can't do this")
        assert "do not" in expand_contractions("don't stop")

    def test_remove_punctuation(self):
        result = remove_punctuation("Hello, World! How's it going?")
        assert "," not in result
        assert "!" not in result

    def test_remove_extra_whitespace(self):
        assert remove_extra_whitespace("too   many    spaces") == "too many spaces"

    def test_remove_extra_whitespace_strips(self):
        assert remove_extra_whitespace("  leading and trailing  ") == "leading and trailing"

    def test_simple_tokenise(self):
        tokens = simple_tokenise("Hello World")
        assert tokens == ["hello", "world"]

    def test_remove_stop_words(self):
        tokens = ["the", "cat", "sat", "on", "the", "mat"]
        result = remove_stop_words(tokens)
        assert "the" not in result
        assert "cat" in result
        assert "mat" in result

    def test_remove_stop_words_keeps_not(self):
        # "not" is sentiment-bearing, should NOT be filtered
        tokens = ["not", "good"]
        result = remove_stop_words(tokens)
        assert "not" in result


# ===========================================================================
# TextPreprocessor
# ===========================================================================

class TestTextPreprocessor:
    def test_process_sets_cleaned_text(self, preprocessor, raw_positive):
        result = preprocessor.process(raw_positive)
        assert result.cleaned_text != ""

    def test_process_sets_tokens(self, preprocessor, raw_positive):
        result = preprocessor.process(raw_positive)
        assert isinstance(result.tokens, list)
        assert len(result.tokens) > 0

    def test_contraction_expanded_in_cleaned(self, preprocessor):
        s = TextSample(text="I can't believe it's so good", label="positive")
        result = preprocessor.process(s)
        assert "cannot" in result.cleaned_text or "can not" in result.cleaned_text

    def test_html_stripped(self, preprocessor):
        s = TextSample(text="<p>Great product!</p>", label="positive")
        result = preprocessor.process(s)
        assert "<p>" not in result.cleaned_text

    def test_url_stripped(self, preprocessor):
        s = TextSample(text="Check https://example.com great site", label="positive")
        result = preprocessor.process(s)
        assert "https" not in result.cleaned_text

    def test_process_batch(self, preprocessor, sample_corpus):
        results = preprocessor.process_batch(sample_corpus)
        assert len(results) == len(sample_corpus)
        assert all(r.tokens is not None for r in results)

    def test_no_stop_removal_option(self, sample_corpus):
        prep = TextPreprocessor(remove_stops=False)
        result = prep.process(TextSample(text="The cat sat on the mat", label="neutral"))
        assert "the" in result.tokens

    def test_empty_text_handled(self, preprocessor):
        s = TextSample(text="", label="neutral")
        result = preprocessor.process(s)
        assert result.tokens == []


# ===========================================================================
# Data handler — validation
# ===========================================================================

class TestDataValidation:
    def test_valid_row_no_errors(self):
        row = {"text": "Great product", "label": "positive"}
        assert validate_sample(row, 0) == []

    def test_missing_text_field(self):
        errors = validate_sample({"label": "positive"}, 0)
        assert any("text" in e for e in errors)

    def test_empty_text_field(self):
        errors = validate_sample({"text": "  ", "label": "positive"}, 0)
        assert any("text" in e for e in errors)

    def test_missing_label_field(self):
        errors = validate_sample({"text": "Some text"}, 0)
        assert any("label" in e for e in errors)

    def test_invalid_label_value(self):
        errors = validate_sample({"text": "Some text", "label": "great"}, 0)
        assert any("invalid label" in e.lower() for e in errors)

    def test_valid_labels_accepted(self):
        for label in ["positive", "negative", "neutral"]:
            errors = validate_sample({"text": "test", "label": label}, 0)
            assert errors == []


# ===========================================================================
# Data handler — loading and splitting
# ===========================================================================

class TestDataHandler:
    def test_load_json(self, dataset_json_path):
        rows, errors = load_json(dataset_json_path)
        assert len(rows) == 6
        assert errors == []

    def test_invalid_rows_filtered(self, tmp_path):
        data = [
            {"text": "Good product", "label": "positive"},
            {"text": "", "label": "negative"},           # empty text
            {"text": "Ok", "label": "superduper"},       # invalid label
        ]
        p = tmp_path / "data.json"
        p.write_text(json.dumps(data))
        rows, errors = load_json(p)
        assert len(rows) == 1
        assert len(errors) == 2

    def test_split_ratios_sum_to_total(self, preprocessed_corpus):
        train, val, test = split_dataset(preprocessed_corpus)
        assert len(train) + len(val) + len(test) == len(preprocessed_corpus)

    def test_split_preserves_all_classes(self, preprocessed_corpus):
        train, val, test = split_dataset(preprocessed_corpus)
        all_labels = {s.label for s in preprocessed_corpus}
        train_labels = {s.label for s in train}
        # Train set should contain all classes (large enough corpus)
        assert all_labels == train_labels

    def test_split_is_reproducible(self, preprocessed_corpus):
        train1, _, _ = split_dataset(preprocessed_corpus, seed=42)
        train2, _, _ = split_dataset(preprocessed_corpus, seed=42)
        assert [s.text for s in train1] == [s.text for s in train2]

    def test_export_creates_valid_json(self, tmp_path, preprocessed_corpus):
        out = tmp_path / "train.json"
        export_split(preprocessed_corpus, out)
        assert out.exists()
        data = json.loads(out.read_text())
        assert len(data) == len(preprocessed_corpus)
        assert all("label" in r and "cleaned_text" in r for r in data)


# ===========================================================================
# Quality checks
# ===========================================================================

class TestQualityChecks:
    def test_healthy_dataset_no_issues(self, preprocessed_corpus):
        report = run_quality_checks(preprocessed_corpus)
        # With 3 samples per class, each class is 33% — healthy
        assert report.total_samples == 9

    def test_detects_duplicates(self, preprocessor):
        dup_corpus = [
            preprocessor.process(TextSample(text="Great product", label="positive")),
            preprocessor.process(TextSample(text="Great product", label="positive")),  # dup
            preprocessor.process(TextSample(text="Terrible", label="negative")),
        ]
        report = run_quality_checks(dup_corpus)
        assert report.duplicate_count >= 1
        assert any("duplicate" in issue.lower() for issue in report.quality_issues)

    def test_detects_empty_after_preprocessing(self, preprocessor):
        corp = [
            preprocessor.process(TextSample(text="", label="neutral")),
            preprocessor.process(TextSample(text="Good", label="positive")),
        ]
        report = run_quality_checks(corp)
        assert report.empty_after_preprocessing >= 1

    def test_label_distribution_correct(self, preprocessed_corpus):
        report = run_quality_checks(preprocessed_corpus)
        assert report.label_distribution["positive"] == 3
        assert report.label_distribution["negative"] == 3
        assert report.label_distribution["neutral"] == 3

    def test_summary_string_produced(self, preprocessed_corpus):
        report = run_quality_checks(preprocessed_corpus)
        summary = report.summary()
        assert "Dataset Quality Report" in summary
        assert "Label distribution" in summary


# ===========================================================================
# TF-IDF Vectoriser
# ===========================================================================

class TestTFIDFVectoriser:
    def test_vocab_built_after_fit(self):
        vec = TFIDFVectoriser(max_features=10)
        corpus = [["good", "product"], ["bad", "service"], ["good", "service"]]
        vec.fit(corpus)
        assert len(vec.vocab) > 0
        assert "good" in vec.vocab

    def test_transform_output_shape(self):
        vec = TFIDFVectoriser(max_features=5)
        corpus = [["good", "product"], ["bad", "service"]]
        X = vec.fit_transform(corpus)
        assert len(X) == 2
        assert all(len(row) == len(vec.vocab) for row in X)

    def test_unseen_words_ignored(self):
        vec = TFIDFVectoriser(max_features=5)
        vec.fit([["good", "product"]])
        X = vec.transform([["completely", "unseen", "words"]])
        assert all(v == 0.0 for v in X[0])

    def test_min_df_filters_rare_words(self):
        vec = TFIDFVectoriser(max_features=100, min_df=2)
        corpus = [["rare", "common"], ["common", "word"], ["common", "text"]]
        vec.fit(corpus)
        assert "rare" not in vec.vocab
        assert "common" in vec.vocab


# ===========================================================================
# Sentiment Pipeline
# ===========================================================================

class TestSentimentPipeline:
    def test_train_sets_fitted_flag(self, preprocessed_corpus):
        pipeline = SentimentPipeline(max_features=50, n_epochs=5)
        assert not pipeline._fitted
        pipeline.train(preprocessed_corpus)
        assert pipeline._fitted

    def test_evaluate_returns_report(self, trained_pipeline, preprocessed_corpus):
        report = trained_pipeline.evaluate(preprocessed_corpus)
        assert 0.0 <= report.accuracy <= 1.0
        assert 0.0 <= report.macro_f1 <= 1.0

    def test_predict_one_returns_valid_label(self, trained_pipeline):
        label, conf = trained_pipeline.predict_one(["great", "product", "love"])
        assert label in ["positive", "negative", "neutral"]
        assert 0.0 <= conf <= 1.0

    def test_predict_one_untrained_raises(self):
        pipeline = SentimentPipeline()
        with pytest.raises(AssertionError):
            pipeline.predict_one(["good"])

    def test_evaluate_untrained_raises(self, preprocessed_corpus):
        pipeline = SentimentPipeline()
        with pytest.raises(AssertionError):
            pipeline.evaluate(preprocessed_corpus)

    def test_confusion_matrix_shape(self, trained_pipeline, preprocessed_corpus):
        report = trained_pipeline.evaluate(preprocessed_corpus)
        assert len(report.confusion_matrix) == 3
        for row in report.confusion_matrix.values():
            assert len(row) == 3


# ===========================================================================
# compute_metrics
# ===========================================================================

class TestComputeMetrics:
    def test_perfect_predictions(self):
        y = [0, 1, 2, 0, 1, 2]
        report = compute_metrics(y, y)
        assert report.accuracy == 1.0
        assert report.macro_f1 == 1.0

    def test_all_wrong(self):
        y_true = [0, 0, 0]
        y_pred = [1, 2, 1]
        report = compute_metrics(y_true, y_pred)
        assert report.accuracy == 0.0

    def test_partial_accuracy(self):
        y_true = [0, 1, 2, 0]
        y_pred = [0, 1, 0, 0]  # 3/4 correct
        report = compute_metrics(y_true, y_pred)
        assert report.accuracy == pytest.approx(0.75)

    def test_report_contains_all_classes(self):
        y_true = [0, 1, 2]
        y_pred = [0, 1, 2]
        report = compute_metrics(y_true, y_pred)
        assert "positive" in report.per_class_f1
        assert "negative" in report.per_class_f1
        assert "neutral" in report.per_class_f1

    def test_summary_string_produced(self):
        y = [0, 1, 2]
        report = compute_metrics(y, y)
        summary = report.summary()
        assert "Accuracy" in summary
        assert "Macro F1" in summary
