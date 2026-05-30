# Sentence-Level Sentiment Trajectory Generation

This README explains the script `generate_sentiment.py`, its inputs, how to run it, and the contents of each output file.

## Overview

`generate_sentiment.py` generates sentence-level sentiment score trajectories for a collection of books.

For each book, the script:

1. Reads book metadata from `data/sampled_books.csv`.
2. Finds the corresponding text file in `data/books/`.
3. Cleans (minimal cleaning) and splits the book text into sentences.
4. Runs a sentiment model on each sentence.
5. Converts model predictions into signed sentiment scores.
6. Saves one numerical trajectory file per book as compressed `.npz`.
7. Saves a combined sentence-level table as `.parquet`.
8. Saves a book-level metadata file recording sentence counts and trajectory file names.

The main output for downstream signal-processing analysis, such as EEMD, is the per-book `.npz` trajectory file.

---

## Input Files

### `data/sampled_books.csv`

This CSV contains the metadata for the sampled books.

Required column:

| Column | Description |
|---|---|
| `filename` | The name of the corresponding book text file inside `data/books/`. |

Other metadata columns are copied into the output files when available, for example:

| Column | Description |
|---|---|
| `isbn13` | ISBN-13 identifier. |
| `isbn` | ISBN identifier. |
| `BISAC` | BISAC category. |
| `Code` | BISAC code. |
| `Description` | BISAC/category description. |
| `subgenre` | Subgenre label or code. |
| `subgenre_name` | Human-readable subgenre name. |

The script assumes that each value in `filename` corresponds to a file located at:

```text
data/books/<filename>
```

---

### `data/books/`

This folder contains the raw book text files.

Each book should be readable as plain text. The script reads files using:

```python
open(book_path, "r", encoding="utf-8", errors="ignore")
```

---

## Sentiment Model

The intended model is:

```text
Intel/distilbert-base-uncased-finetuned-sst-2-english-int8-static-inc
```

This is an Intel INT8 quantized DistilBERT model fine-tuned on SST-2.

However, this INT8 model requires the `optimum-intel` and `neural-compressor` packages. If those packages are not installed, a standard Transformers fallback should use a floating-point SST-2 model such as:

```text
distilbert/distilbert-base-uncased-finetuned-sst-2-english
```

The SST-2 model outputs two labels:

```text
POSITIVE
NEGATIVE
```

The script converts the model output into a signed sentiment score:

| Model label | Confidence | Signed score |
|---|---:|---:|
| `POSITIVE` | `p` | `+p` |
| `NEGATIVE` | `p` | `-p` |

Therefore, `sentiment_score` lies approximately in:

```text
[-1, 1]
```

Positive values indicate positive sentiment; negative values indicate negative sentiment.

---

## Running the Script

Run a small test first:

```bash
python3 generate_sentiment.py --limit 3
```

Run the full dataset:

```bash
python3 generate_sentiment.py
```

Optional arguments:

| Argument | Default | Description |
|---|---:|---|
| `--sampled_csv` | `data/sampled_books.csv` | Path to the sampled book metadata CSV. |
| `--books_dir` | `data/books` | Folder containing book text files. |
| `--output_dir` | `results/sentence_sentiment` | Output directory. |
| `--batch_size` | `64` | Number of sentences processed per model batch. |
| `--limit` | `None` | If provided, only process the first `N` books. Useful for testing. |
| `--save_sentence_text` | off | If used, keeps the full sentence text in the combined Parquet file. |

Example with sentence text saved:

```bash
python3 generate_sentiment.py --save_sentence_text
```

---

## Output Folder Structure

By default, the script writes outputs to:

```text
results/sentence_sentiment/
```

The expected output structure is:

```text
results/sentence_sentiment/
    all_books_sentence_sentiment.parquet
    book_sentiment_metadata.csv
    book_sentiment_metadata.parquet
    errors.txt
    trajectories_npz/
        <book_1>.npz
        <book_2>.npz
        ...
```

`errors.txt` is created only if some books fail to process.

---

## Output File: `all_books_sentence_sentiment.parquet`

This is the combined sentence-level table for all successfully processed books.

Each row corresponds to one sentence from one book.

Typical columns:

| Column | Description |
|---|---|
| `isbn13` | ISBN-13 copied from `sampled_books.csv`, if available. |
| `isbn` | ISBN copied from `sampled_books.csv`, if available. |
| `filename` | Original book text filename. |
| `BISAC` | BISAC category copied from metadata, if available. |
| `Code` | BISAC code copied from metadata, if available. |
| `Description` | Category description copied from metadata, if available. |
| `subgenre` | Subgenre copied from metadata, if available. |
| `subgenre_name` | Subgenre name copied from metadata, if available. |
| `num_sentences` | Total number of sentences detected in that book. This value is repeated for every sentence from the same book. |
| `sentence_id` | Zero-based sentence index within the book. |
| `sentiment_label` | Model-predicted label, usually `POSITIVE` or `NEGATIVE`. |
| `sentiment_confidence` | Model confidence for the predicted label. |
| `sentiment_score` | Signed sentiment score: positive confidence for positive sentences and negative confidence for negative sentences. |
| `sentence` | Original sentence text. Included only if the script is run with `--save_sentence_text`. |

This file is useful for sentence-level inspection, debugging, filtering, and joining with metadata.

Example loading code:

```python
import pandas as pd

df = pd.read_parquet("results/sentence_sentiment/all_books_sentence_sentiment.parquet")
df.head()
```

---

## Output File: `book_sentiment_metadata.csv`

This is the main book-level metadata file.

Each row corresponds to one successfully processed book.

Typical columns:

| Column | Description |
|---|---|
| `isbn13` | ISBN-13 copied from `sampled_books.csv`, if available. |
| `isbn` | ISBN copied from `sampled_books.csv`, if available. |
| `filename` | Original book text filename. |
| `BISAC` | BISAC category copied from metadata, if available. |
| `Code` | BISAC code copied from metadata, if available. |
| `Description` | Category description copied from metadata, if available. |
| `subgenre` | Subgenre copied from metadata, if available. |
| `subgenre_name` | Subgenre name copied from metadata, if available. |
| `num_sentences` | Total number of sentences detected in the book. |
| `trajectory_file` | Name of the `.npz` trajectory file for this book. This should be only the file name, not the full path. |

Example:

```text
trajectory_file
9781478938477_some_book_name.npz
```

not:

```text
results/sentence_sentiment/trajectories_npz/9781478938477_some_book_name.npz
```

Example loading code:

```python
import pandas as pd

metadata = pd.read_csv("results/sentence_sentiment/book_sentiment_metadata.csv")
metadata.head()
```

---

## Output File: `book_sentiment_metadata.parquet`

This contains the same information as `book_sentiment_metadata.csv`, but stored in Parquet format.

Use the CSV version for quick manual inspection and the Parquet version for faster programmatic loading.

Example:

```python
metadata = pd.read_parquet("results/sentence_sentiment/book_sentiment_metadata.parquet")
```

---

## Output Folder: `trajectories_npz/`

This folder contains one compressed NumPy `.npz` file per book.

Each `.npz` file stores the numerical sentiment trajectory and related arrays.

Typical arrays inside each `.npz` file:

| Array name | Shape / Type | Description |
|---|---|---|
| `isbn13` | scalar string | ISBN-13 for the book, if available. |
| `isbn` | scalar string | ISBN for the book, if available. |
| `filename` | scalar string | Original book text filename. |
| `BISAC` | scalar string | BISAC category, if available. |
| `Code` | scalar string | BISAC code, if available. |
| `Description` | scalar string | Metadata description, if available. |
| `subgenre` | scalar string | Subgenre, if available. |
| `subgenre_name` | scalar string | Subgenre name, if available. |
| `num_sentences` | scalar integer | Total number of sentences detected in the book. |
| `sentence_id` | array of shape `(num_sentences,)` | Zero-based sentence indices. |
| `sentiment_score` | array of shape `(num_sentences,)` | Main signed sentiment trajectory. |
| `sentiment_confidence` | array of shape `(num_sentences,)` | Model confidence for each sentence. |
| `sentiment_label` | array of shape `(num_sentences,)` | Model label for each sentence. |

The most important array for trajectory analysis is:

```text
sentiment_score
```

Example loading code:

```python
from pathlib import Path
import numpy as np
import pandas as pd

metadata = pd.read_csv("results/sentence_sentiment/book_sentiment_metadata.csv")
trajectory_dir = Path("results/sentence_sentiment/trajectories_npz")

row = metadata.iloc[0]
trajectory_path = trajectory_dir / row["trajectory_file"]

data = np.load(trajectory_path, allow_pickle=True)

trajectory = data["sentiment_score"]
num_sentences = int(data["num_sentences"])

print(num_sentences)
print(trajectory.shape)
```

---

## Output File: `errors.txt`

This file is created only if some books fail during processing.

Each line records one error, such as:

```text
Missing file: data/books/example.txt
No sentences found: data/books/example.txt
Model failed on data/books/example.txt, batch starting 1024: ...
```

If `errors.txt` does not exist, then no processing errors were recorded.

---


## Notes on Sentence Splitting

The script uses a lightweight regular-expression sentence splitter.

This is fast and avoids extra dependencies, but it is not perfect. It may split incorrectly around abbreviations, initials, dialogue, titles, or unusual punctuation.

For a more rigorous version, consider replacing the splitter with `spaCy` or `Stanza`.

---

## Recommended Use in Later Analysis

For EEMD or other signal-processing analysis, use the `.npz` files in `trajectories_npz/`.

The typical workflow is:

```python
data = np.load("results/sentence_sentiment/trajectories_npz/<trajectory_file>.npz", allow_pickle=True)
x = data["sentiment_score"]
```

Here `x` is the ordered sentence-level sentiment trajectory for one book.

Use `book_sentiment_metadata.csv` to map each trajectory file back to book-level metadata such as filename, genre, subgenre, and total sentence count.

## For Shuffling Analysis

You only need to shuffle the time series for the shuffling test. But raw text data is also provided in `data/books`

--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

# Sentence-to-Sentence Semantic Trajectory Generation

This section explains the script `generate_semantics.py`, its inputs, how to run it, and the contents of each output file.

`generate_semantics.py` is the semantic analogue of `generate_sentiment.py`. It uses the same book-reading, minimal text-cleaning, sentence-splitting, progress tracking, metadata handling, `.npz` storage, and Parquet storage pattern. The main difference is that it replaces sentence-level sentiment scores with SBERT-based sentence-to-sentence semantic similarity.

## Overview

`generate_semantics.py` generates sentence-level semantic similarity trajectories for a collection of books.

For each book, the script:

1. Reads book metadata from `data/sampled_books.csv`.
2. Finds the corresponding text file in `data/books/`.
3. Cleans and splits the book text into sentences using the same cleaning and sentence-splitting logic as `generate_sentiment.py`.
4. Embeds every sentence using an SBERT model.
5. Computes cosine similarity between each sentence and the immediately previous sentence.
6. Pads the first sentence with value `0.0`, because it has no previous sentence.
7. Saves one numerical trajectory file per book as compressed `.npz`.
8. Saves a combined sentence-level table as `.parquet`.
9. Saves a book-level metadata file recording sentence counts and trajectory file names.

The main output for downstream signal-processing analysis, such as EEMD, is the per-book `.npz` trajectory file.

---

## Input Files

The input files are the same as for `generate_sentiment.py`.

### `data/sampled_books.csv`

Required column:

| Column | Description |
|---|---|
| `filename` | The name of the corresponding book text file inside `data/books/`. |

Other metadata columns are copied into the output files when available:

| Column | Description |
|---|---|
| `isbn13` | ISBN-13 identifier. |
| `isbn` | ISBN identifier. |
| `BISAC` | BISAC category. |
| `Code` | BISAC code. |
| `Description` | BISAC/category description. |
| `subgenre` | Subgenre label or code. |
| `subgenre_name` | Human-readable subgenre name. |

The script assumes that each value in `filename` corresponds to a file located at:

```text
data/books/<filename>
```

### `data/books/`

This folder contains the raw book text files.

Each book should be readable as plain text. The script reads files using:

```python
open(book_path, "r", encoding="utf-8", errors="ignore")
```

---

## Semantic Model

The default SBERT model is:

```text
sentence-transformers/all-MiniLM-L6-v2
```

This model maps each sentence to a dense vector embedding.

The script normalizes the embeddings and then computes dot products between consecutive sentence embeddings. Since the embeddings are normalized, the dot product is the same as cosine similarity.

---

## Target Quantity

The main trajectory is:

```text
sbert_cosine_to_previous
```

For sentence index `i`:

```python
sbert_cosine_to_previous[0] = 0.0
sbert_cosine_to_previous[i] = cosine(sentence_i, sentence_{i-1})  # for i >= 1
```

Interpretation:

| Value | Meaning |
|---:|---|
| Close to `1` | Consecutive sentences are semantically very similar. |
| Around `0` | Consecutive sentences are weakly related or unrelated in the embedding space. |
| Negative | Consecutive sentences point in opposite semantic directions in the embedding space. This is uncommon but possible. |

Important note: `sbert_cosine_to_previous` is technically a **semantic similarity** trajectory, not a semantic change trajectory.

If you want a semantic **change** or distance-like trajectory, use:

```python
semantic_change = 1 - sbert_cosine_to_previous
semantic_change[0] = 0.0
```

Then larger values indicate larger sentence-to-sentence semantic jumps.

---

## Installation

Install the required packages:

```bash
pip install sentence-transformers pandas numpy tqdm pyarrow
```

If you want GPU acceleration, make sure your PyTorch installation supports CUDA.

---

## Running the Script

Run a small test first:

```bash
python3 generate_semantics.py --limit 3
```

Run the full dataset:

```bash
python3 generate_semantics.py
```

Optional arguments:

| Argument | Default | Description |
|---|---:|---|
| `--sampled_csv` | `data/sampled_books.csv` | Path to the sampled book metadata CSV. |
| `--books_dir` | `data/books` | Folder containing book text files. |
| `--output_dir` | `results/sentence_semantics` | Output directory. |
| `--batch_size` | `64` | Number of sentences embedded per SBERT batch. |
| `--limit` | `None` | If provided, only process the first `N` books. Useful for testing. |
| `--save_sentence_text` | off | If used, keeps the full sentence text in the combined Parquet file. |

Example with sentence text saved:

```bash
python3 generate_semantics.py --save_sentence_text
```

---

## Output Folder Structure

By default, the script writes outputs to:

```text
results/sentence_semantics/
```

The expected output structure is:

```text
results/sentence_semantics/
    all_books_sentence_semantics.parquet
    book_semantics_metadata.csv
    book_semantics_metadata.parquet
    errors.txt
    trajectories_npz/
        <book_1>.npz
        <book_2>.npz
        ...
```

`errors.txt` is created only if some books fail to process.

---

## Output File: `all_books_sentence_semantics.parquet`

This is the combined sentence-level table for all successfully processed books.

Each row corresponds to one sentence from one book.

Typical columns:

| Column | Description |
|---|---|
| `isbn13` | ISBN-13 copied from `sampled_books.csv`, if available. |
| `isbn` | ISBN copied from `sampled_books.csv`, if available. |
| `filename` | Original book text filename. |
| `BISAC` | BISAC category copied from metadata, if available. |
| `Code` | BISAC code copied from metadata, if available. |
| `Description` | Category description copied from metadata, if available. |
| `subgenre` | Subgenre copied from metadata, if available. |
| `subgenre_name` | Subgenre name copied from metadata, if available. |
| `num_sentences` | Total number of sentences detected in that book. This value is repeated for every sentence from the same book. |
| `sentence_id` | Zero-based sentence index within the book. |
| `sbert_cosine_to_previous` | Cosine similarity between the current sentence and the previous sentence. The first sentence is padded with `0.0`. |
| `sentence` | Original sentence text. Included only if the script is run with `--save_sentence_text`. |

This file is useful for sentence-level inspection, debugging, filtering, and joining with metadata.

Example loading code:

```python
import pandas as pd

df = pd.read_parquet("results/sentence_semantics/all_books_sentence_semantics.parquet")
df.head()
```

---

## Output File: `book_semantics_metadata.csv`

This is the main book-level metadata file.

Each row corresponds to one successfully processed book.

Typical columns:

| Column | Description |
|---|---|
| `isbn13` | ISBN-13 copied from `sampled_books.csv`, if available. |
| `isbn` | ISBN copied from `sampled_books.csv`, if available. |
| `filename` | Original book text filename. |
| `BISAC` | BISAC category copied from metadata, if available. |
| `Code` | BISAC code copied from metadata, if available. |
| `Description` | Category description copied from metadata, if available. |
| `subgenre` | Subgenre copied from metadata, if available. |
| `subgenre_name` | Subgenre name copied from metadata, if available. |
| `num_sentences` | Total number of sentences detected in the book. |
| `trajectory_file` | Name of the `.npz` trajectory file for this book. This should be only the file name, not the full path. |

Example:

```text
trajectory_file
9781478938477_some_book_name.npz
```

not:

```text
results/sentence_semantics/trajectories_npz/9781478938477_some_book_name.npz
```

Example loading code:

```python
import pandas as pd

metadata = pd.read_csv("results/sentence_semantics/book_semantics_metadata.csv")
metadata.head()
```

---

## Output File: `book_semantics_metadata.parquet`

This contains the same information as `book_semantics_metadata.csv`, but stored in Parquet format.

Use the CSV version for quick manual inspection and the Parquet version for faster programmatic loading.

Example:

```python
metadata = pd.read_parquet("results/sentence_semantics/book_semantics_metadata.parquet")
```

---

## Output Folder: `trajectories_npz/`

This folder contains one compressed NumPy `.npz` file per book.

Each `.npz` file stores the numerical semantic trajectory and related arrays.

Typical arrays inside each `.npz` file:

| Array name | Shape / Type | Description |
|---|---|---|
| `isbn13` | scalar string | ISBN-13 for the book, if available. |
| `isbn` | scalar string | ISBN for the book, if available. |
| `filename` | scalar string | Original book text filename. |
| `BISAC` | scalar string | BISAC category, if available. |
| `Code` | scalar string | BISAC code, if available. |
| `Description` | scalar string | Metadata description, if available. |
| `subgenre` | scalar string | Subgenre, if available. |
| `subgenre_name` | scalar string | Subgenre name, if available. |
| `num_sentences` | scalar integer | Total number of sentences detected in the book. |
| `sentence_id` | array of shape `(num_sentences,)` | Zero-based sentence indices. |
| `sbert_cosine_to_previous` | array of shape `(num_sentences,)` | Main sentence-to-sentence semantic similarity trajectory. |

The most important array for trajectory analysis is:

```text
sbert_cosine_to_previous
```

Example loading code:

```python
from pathlib import Path
import numpy as np
import pandas as pd

metadata = pd.read_csv("results/sentence_semantics/book_semantics_metadata.csv")
trajectory_dir = Path("results/sentence_semantics/trajectories_npz")

row = metadata.iloc[0]
trajectory_path = trajectory_dir / row["trajectory_file"]

data = np.load(trajectory_path, allow_pickle=True)

trajectory = data["sbert_cosine_to_previous"]
num_sentences = int(data["num_sentences"])

print(num_sentences)
print(trajectory.shape)
print(trajectory[:10])
```

---

## Output File: `errors.txt`

This file is created only if some books fail during processing.

Each line records one error, such as:

```text
Missing file: data/books/example.txt
No sentences found: data/books/example.txt
SBERT failed on data/books/example.txt: ...
```

If `errors.txt` does not exist, then no processing errors were recorded.

---

## Recommended Use in Later Analysis

For EEMD or other signal-processing analysis, use the `.npz` files in `trajectories_npz/`.

The typical workflow is:

```python
data = np.load("results/sentence_semantics/trajectories_npz/<trajectory_file>.npz", allow_pickle=True)
x_similarity = data["sbert_cosine_to_previous"]
```

Here `x_similarity` is the ordered sentence-level semantic similarity trajectory for one book.

If you want semantic change rather than similarity:

```python
x_change = 1 - x_similarity
x_change[0] = 0.0
```

Use `book_semantics_metadata.csv` to map each trajectory file back to book-level metadata such as filename, genre, subgenre, and total sentence count.

## For Shuffling Analysis

You only need to shuffle the time series for the shuffling test. The raw text data is also provided in `data/books`, but the main semantic trajectory for each book is already stored in the corresponding `.npz` file.
