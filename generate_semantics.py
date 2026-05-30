import re
import html
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm
from sentence_transformers import SentenceTransformer


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def clean_text(text: str) -> str:
    """
    Basic cleanup for txt files converted from epub/html.
    Same cleaning as generate_sentiment.py.
    """
    text = html.unescape(text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def split_into_sentences(text: str):
    """
    Lightweight sentence splitter without requiring nltk downloads.
    Same sentence splitting as generate_sentiment.py.
    """
    text = clean_text(text)

    sentences = re.split(
        r"(?<=[.!?])\s+(?=[\"'“”‘’A-Z])",
        text
    )

    sentences = [s.strip() for s in sentences if len(s.strip()) >= 5]

    return sentences


def load_sbert_model():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = SentenceTransformer(MODEL_NAME, device=device)

    print(f"Loaded SBERT model: {MODEL_NAME}")
    print(f"Device: {device}")

    return model


def compute_consecutive_cosine_similarity(
    sentences,
    model,
    batch_size: int = 64,
):
    """
    Computes SBERT cosine similarity between consecutive sentences.

    Output:
        semantic_similarity[i] = cos(sentence_i, sentence_{i-1})

    The first sentence has no previous sentence, so:
        semantic_similarity[0] = 0.0
    """
    num_sentences = len(sentences)

    if num_sentences == 0:
        return np.array([], dtype=np.float32)

    embeddings = model.encode(
        sentences,
        batch_size=batch_size,
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )

    semantic_similarity = np.zeros(num_sentences, dtype=np.float32)

    if num_sentences >= 2:
        # Because embeddings are normalized, dot product equals cosine similarity.
        consecutive_cosines = np.sum(
            embeddings[1:] * embeddings[:-1],
            axis=1,
        )

        semantic_similarity[1:] = consecutive_cosines.astype(np.float32)

    return semantic_similarity


def safe_file_stem(filename: str):
    stem = Path(filename).stem
    stem = stem.replace(" ", "_")
    stem = re.sub(r"[^A-Za-z0-9_\-]+", "_", stem)
    return stem


def process_one_book(
    row,
    books_dir: Path,
    trajectory_dir: Path,
    model,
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

    try:
        semantic_similarity = compute_consecutive_cosine_similarity(
            sentences=sentences,
            model=model,
            batch_size=batch_size,
        )
    except Exception as e:
        return None, None, f"SBERT failed on {book_path}: {e}"

    sentence_ids = np.arange(num_sentences, dtype=np.int32)

    df_book = pd.DataFrame(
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
            "sentence_id": sentence_ids,
            "sentence": sentences,
            "sbert_cosine_to_previous": semantic_similarity,
        }
    )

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
        sbert_cosine_to_previous=semantic_similarity,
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
        default="results/sentence_semantics",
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

    model = load_sbert_model()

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
            model=model,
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

        sentence_parquet_path = output_dir / "all_books_sentence_semantics.parquet"
        combined_df.to_parquet(sentence_parquet_path, index=False)

        print("Saved sentence-level Parquet file to:")
        print(sentence_parquet_path)

    if metadata_records:
        metadata_df = pd.DataFrame(metadata_records)

        metadata_csv_path = output_dir / "book_semantics_metadata.csv"
        metadata_parquet_path = output_dir / "book_semantics_metadata.parquet"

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