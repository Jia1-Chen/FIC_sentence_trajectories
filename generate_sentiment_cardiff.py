import os
import re
import html
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm
from transformers import AutoTokenizer, AutoModelForSequenceClassification, pipeline


# CardiffNLP 3-class sentiment model:
# labels: negative, neutral, positive
MODEL_NAME = "cardiffnlp/twitter-roberta-base-sentiment-latest"


def clean_text(text: str) -> str:
    """
    Basic cleanup for txt files converted from epub/html.
    """
    text = html.unescape(text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def split_into_sentences(text: str):
    """
    Lightweight sentence splitter without requiring nltk downloads.

    For a more serious paper version, you may later replace this with
    spaCy or Stanza sentence segmentation.
    """
    text = clean_text(text)

    sentences = re.split(
        r"(?<=[.!?])\s+(?=[\"'“”‘’A-Z])",
        text
    )

    sentences = [s.strip() for s in sentences if len(s.strip()) >= 5]

    return sentences


def load_sentiment_pipeline():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)

    device = 0 if torch.cuda.is_available() else -1

    sentiment_pipe = pipeline(
        task="sentiment-analysis",
        model=model,
        tokenizer=tokenizer,
        device=device,
        truncation=True,
        max_length=512,
        top_k=None,  # return all class probabilities
    )

    print(f"Loaded model: {MODEL_NAME}")
    print(f"Device: {'cuda' if device == 0 else 'cpu'}")

    return sentiment_pipe


def normalize_label(label: str) -> str:
    """
    Normalize model labels.

    CardiffNLP models usually return labels like:
        negative, neutral, positive

    But this function also handles LABEL_0/LABEL_1/LABEL_2 just in case.
    """
    label = str(label).lower()

    label_map = {
        "label_0": "negative",
        "label_1": "neutral",
        "label_2": "positive",
        "negative": "negative",
        "neutral": "neutral",
        "positive": "positive",
        "neg": "negative",
        "neu": "neutral",
        "pos": "positive",
    }

    return label_map.get(label, label)


def sentiment_score_from_output(output):
    """
    Convert CardiffNLP 3-class sentiment output into a continuous score.

    The pipeline output with top_k=None should look like:
        [
            {"label": "negative", "score": ...},
            {"label": "neutral", "score": ...},
            {"label": "positive", "score": ...},
        ]

    We define:
        sentiment_score = P(positive) - P(negative)

    This gives:
        negative sentiment near -1
        neutral sentiment near 0
        positive sentiment near +1
    """
    probs = {}

    for item in output:
        label = normalize_label(item["label"])
        probs[label] = float(item["score"])

    p_neg = probs.get("negative", np.nan)
    p_neu = probs.get("neutral", np.nan)
    p_pos = probs.get("positive", np.nan)

    sentiment_score = p_pos - p_neg

    best_label = max(probs, key=probs.get).upper()
    confidence = probs[best_label.lower()]

    return best_label, confidence, sentiment_score, p_neg, p_neu, p_pos


def safe_file_stem(filename: str):
    stem = Path(filename).stem
    stem = stem.replace(" ", "_")
    stem = re.sub(r"[^A-Za-z0-9_\-]+", "_", stem)
    return stem


def process_one_book(
    row,
    books_dir: Path,
    trajectory_dir: Path,
    sentiment_pipe,
    batch_size: int = 64,
):
    filename = str(row["filename"])
    book_path = books_dir / filename

    if not book_path.exists():
        return None, None, f"Missing file: {book_path}"

    try:
        with open(book_path, "r", encoding="utf-8", errors="ignore") as f:
            text = f.read()
    except Exception as e:
        return None, None, f"Could not read file {book_path}: {e}"

    sentences = split_into_sentences(text)
    num_sentences = len(sentences)

    if num_sentences == 0:
        return None, None, f"No sentences found: {book_path}"

    records = []

    for start in tqdm(
        range(0, num_sentences, batch_size),
        desc=f"Sentiment: {filename}",
        leave=False,
    ):
        batch_sentences = sentences[start : start + batch_size]

        try:
            outputs = sentiment_pipe(
                batch_sentences,
                batch_size=batch_size,
                truncation=True,
                max_length=512,
                top_k=None,
            )
        except Exception as e:
            return None, None, f"Model failed on {book_path}, batch starting {start}: {e}"

        for j, output in enumerate(outputs):
            sentence_id = start + j

            label, confidence, sentiment_score, p_neg, p_neu, p_pos = (
                sentiment_score_from_output(output)
            )

            records.append(
                {
                    "isbn13": row.get("isbn13", None),
                    "isbn": row.get("isbn", None),
                    "filename": filename,
                    "BISAC": row.get("BISAC", None),
                    "Code": row.get("Code", None),
                    "Description": row.get("Description", None),
                    "subgenre": row.get("subgenre", None),
                    "subgenre_name": row.get("subgenre_name", None),
                    "num_sentences": num_sentences,
                    "sentence_id": sentence_id,
                    "sentence": batch_sentences[j],
                    "sentiment_label": label,
                    "sentiment_confidence": confidence,
                    "sentiment_score": sentiment_score,
                    "sentiment_prob_negative": p_neg,
                    "sentiment_prob_neutral": p_neu,
                    "sentiment_prob_positive": p_pos,
                }
            )

    df_book = pd.DataFrame(records)

    scores = df_book["sentiment_score"].to_numpy(dtype=np.float32)
    confidences = df_book["sentiment_confidence"].to_numpy(dtype=np.float32)
    p_neg = df_book["sentiment_prob_negative"].to_numpy(dtype=np.float32)
    p_neu = df_book["sentiment_prob_neutral"].to_numpy(dtype=np.float32)
    p_pos = df_book["sentiment_prob_positive"].to_numpy(dtype=np.float32)
    labels = df_book["sentiment_label"].to_numpy()
    sentence_ids = df_book["sentence_id"].to_numpy(dtype=np.int32)

    isbn13 = str(row.get("isbn13", ""))
    safe_name = safe_file_stem(filename)

    if isbn13 and isbn13 != "nan":
        trajectory_name = f"{isbn13}_{safe_name}.npz"
    else:
        trajectory_name = f"{safe_name}.npz"

    trajectory_path = trajectory_dir / trajectory_name

    np.savez_compressed(
        trajectory_path,
        isbn13=isbn13,
        isbn=str(row.get("isbn", "")),
        filename=filename,
        BISAC=str(row.get("BISAC", "")),
        Code=str(row.get("Code", "")),
        Description=str(row.get("Description", "")),
        subgenre=str(row.get("subgenre", "")),
        subgenre_name=str(row.get("subgenre_name", "")),
        num_sentences=np.array(num_sentences, dtype=np.int32),
        sentence_id=sentence_ids,
        sentiment_score=scores,
        sentiment_confidence=confidences,
        sentiment_label=labels,
        sentiment_prob_negative=p_neg,
        sentiment_prob_neutral=p_neu,
        sentiment_prob_positive=p_pos,
    )

    metadata = {
        "isbn13": row.get("isbn13", None),
        "isbn": row.get("isbn", None),
        "filename": filename,
        "BISAC": row.get("BISAC", None),
        "Code": row.get("Code", None),
        "Description": row.get("Description", None),
        "subgenre": row.get("subgenre", None),
        "subgenre_name": row.get("subgenre_name", None),
        "num_sentences": num_sentences,
        "trajectory_file": trajectory_name,
        "model_name": MODEL_NAME,
        "sentiment_score_definition": "P(positive) - P(negative)",
    }

    return df_book, metadata, None


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--sampled_csv",
        type=str,
        default="data/sampled_books.csv",
    )
    parser.add_argument(
        "--books_dir",
        type=str,
        default="data/books",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="results/sentence_sentiment_cardiff",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=64,
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional limit for testing on the first N books.",
    )
    parser.add_argument(
        "--save_sentence_text",
        action="store_true",
        help="If used, keep full sentence text in the Parquet file.",
    )

    args = parser.parse_args()

    sampled_csv = Path(args.sampled_csv)
    books_dir = Path(args.books_dir)
    output_dir = Path(args.output_dir)
    trajectory_dir = output_dir / "trajectories_npz"

    output_dir.mkdir(parents=True, exist_ok=True)
    trajectory_dir.mkdir(parents=True, exist_ok=True)

    sampled_df = pd.read_csv(sampled_csv)

    if "filename" not in sampled_df.columns:
        raise ValueError("sampled_books.csv must contain a 'filename' column.")

    if args.limit is not None:
        sampled_df = sampled_df.head(args.limit).copy()

    sentiment_pipe = load_sentiment_pipeline()

    all_book_dfs = []
    metadata_records = []
    errors = []

    for _, row in tqdm(
        sampled_df.iterrows(),
        total=len(sampled_df),
        desc="Books",
    ):
        df_book, metadata, error = process_one_book(
            row=row,
            books_dir=books_dir,
            trajectory_dir=trajectory_dir,
            sentiment_pipe=sentiment_pipe,
            batch_size=args.batch_size,
        )

        if error is not None:
            errors.append(error)
            continue

        if df_book is not None:
            if not args.save_sentence_text:
                df_book = df_book.drop(columns=["sentence"])

            all_book_dfs.append(df_book)

        if metadata is not None:
            metadata_records.append(metadata)

    if all_book_dfs:
        combined_df = pd.concat(all_book_dfs, ignore_index=True)

        sentence_parquet_path = output_dir / "all_books_sentence_sentiment.parquet"
        combined_df.to_parquet(sentence_parquet_path, index=False)

        print("Saved sentence-level Parquet file to:")
        print(sentence_parquet_path)

    if metadata_records:
        metadata_df = pd.DataFrame(metadata_records)

        metadata_csv_path = output_dir / "book_sentiment_metadata.csv"
        metadata_parquet_path = output_dir / "book_sentiment_metadata.parquet"

        metadata_df.to_csv(metadata_csv_path, index=False)
        metadata_df.to_parquet(metadata_parquet_path, index=False)

        print("Saved book-level metadata to:")
        print(metadata_csv_path)
        print(metadata_parquet_path)

    if errors:
        error_path = output_dir / "errors.txt"

        with open(error_path, "w", encoding="utf-8") as f:
            for err in errors:
                f.write(err + "\n")

        print("Some books had errors. See:")
        print(error_path)

    print("Done.")


if __name__ == "__main__":
    main()