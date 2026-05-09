"""
CLI runner for the NLP Sentiment Analysis Pipeline.

Usage
-----
python run_pipeline.py --dataset data/raw/sample_reviews.json
python run_pipeline.py --dataset data/raw/sample_reviews.json --predict "This product is amazing!"
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from preprocessor import TextPreprocessor, TextSample
from data_handler import load_json, rows_to_samples, run_quality_checks, split_dataset, export_split
from model import SentimentPipeline

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")


def main():
    parser = argparse.ArgumentParser(description="NLP Sentiment Analysis Pipeline")
    parser.add_argument("--dataset", required=True, help="Path to labelled JSON dataset")
    parser.add_argument("--predict", default=None, help="Single text string to classify")
    parser.add_argument("--output-dir", default="data/processed", help="Output directory for splits")
    args = parser.parse_args()

    # 1. Load data
    rows, errors = load_json(args.dataset)
    if errors:
        print(f"\n⚠  {len(errors)} validation error(s):")
        for e in errors:
            print(f"   {e}")
    if not rows:
        print("No valid samples. Exiting.")
        sys.exit(1)

    samples = rows_to_samples(rows)

    # 2. Preprocess
    print("\n[1/4] Preprocessing text...")
    preprocessor = TextPreprocessor(remove_stops=True)
    samples = preprocessor.process_batch(samples)

    # 3. Quality check
    print("[2/4] Running quality checks...")
    report = run_quality_checks(samples)
    print(report.summary())

    # 4. Split
    print("\n[3/4] Splitting dataset...")
    train, val, test = split_dataset(samples)
    print(f"  Train: {len(train)}  |  Val: {len(val)}  |  Test: {len(test)}")
    export_split(train, f"{args.output_dir}/train.json")
    export_split(val,   f"{args.output_dir}/val.json")
    export_split(test,  f"{args.output_dir}/test.json")

    # 5. Train
    print("\n[4/4] Training sentiment classifier...")
    pipeline = SentimentPipeline(max_features=2000, n_epochs=100)
    pipeline.train(train)

    # 6. Evaluate
    eval_report = pipeline.evaluate(test if test else val)
    print(eval_report.summary())

    # 7. Optional single prediction
    if args.predict:
        text = args.predict
        cleaned = preprocessor.clean(text)
        tokens = preprocessor.tokenise(cleaned)
        label, confidence = pipeline.predict_one(tokens)
        print(f'\n→ Prediction for: "{text}"')
        print(f'  Label      : {label}')
        print(f'  Confidence : {confidence:.0%}')


if __name__ == "__main__":
    main()
