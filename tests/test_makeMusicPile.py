# AI Generated tests for music pile data prep
"""Checks for scripts/makeMusicPile.py on tiny hand-made documents and parquet files (no download)."""

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from scripts.makeMusicPile import EOS_ID, iterParquetDocuments, packSplit, textHash, verifySavedSplits
from src.data import save_rows


def encodeCharacters(text): # stand-in tokenizer: one token per character, ids well below EOS_ID
    return [ord(character) for character in text]


def makeDocuments(texts, firstId): # MusicPile-shaped documents with consecutive ids
    return [{"id": firstId + i, "text": text, "src": "test"} for i, text in enumerate(texts)]


def saveSplit(outDir, split, rows, docIds): # writes the files verifySavedSplits reads
    save_rows(rows, outDir / f"musicpile_{split}.npy", info={})
    np.save(outDir / f"musicpile_{split}_docids.npy", np.array(docIds, dtype=np.int64))


def test_every_document_is_followed_by_eos_and_the_used_documents_are_recorded():
    documents = makeDocuments(["ab", "cde", "f", "ghij"], firstId=10)  # stream: a b E c d e E f E g h i j E
    rows, used, numSkipped = packSplit(iter(documents), encodeCharacters, maxTokens=8, seqLen=4)
    E = EOS_ID
    assert rows.tolist() == [[97, 98, E, 99], [100, 101, E, 102]]
    assert [d["id"] for d in used] == [10, 11, 12]  # stopped after the document that crossed 8 tokens
    assert numSkipped == 0


def test_documents_dropped_with_the_incomplete_last_row_are_not_recorded_as_used():
    # Stream a b E c E d E reaches maxTokens 6, but only one full row of 4 is kept: a b E c. "d" is not in the data,
    # and recording it as used would fail the verifier's EOS-per-document check
    documents = makeDocuments(["ab", "c", "d"], firstId=0)
    rows, used, _ = packSplit(iter(documents), encodeCharacters, maxTokens=6, seqLen=4)
    assert rows.tolist() == [[97, 98, EOS_ID, 99]]
    assert [d["text"] for d in used] == ["ab", "c"]


def test_validation_skips_texts_already_in_train_and_counts_them():
    train = makeDocuments(["abc", "def"], firstId=0)
    _, trainUsed, _ = packSplit(iter(train), encodeCharacters, maxTokens=100, seqLen=2)
    trainHashes = frozenset(textHash(d["text"]) for d in trainUsed)
    val = makeDocuments(["xyz", "def", "uvw"], firstId=100)  # "def" duplicates a training document under another id
    rows, valUsed, numSkipped = packSplit(iter(val), encodeCharacters, maxTokens=100, seqLen=2, excludedHashes=trainHashes)
    assert [d["text"] for d in valUsed] == ["xyz", "uvw"]
    assert numSkipped == 1
    assert encodeCharacters("def")[0] not in rows  # 'd' appears in no validation row


def test_parquet_documents_come_back_in_file_order_with_all_fields(tmp_path):
    documents = makeDocuments([f"text {i}" for i in range(2500)], firstId=0)  # more than one reader batch of 1024
    pq.write_table(pa.Table.from_pylist(documents), tmp_path / "part.parquet")
    assert list(iterParquetDocuments(tmp_path / "part.parquet")) == documents


def test_two_parquet_files_give_disjoint_splits_that_pass_verification(tmp_path):
    # The real pipeline on tiny files: train from one file, val from another that repeats one training text
    trainDocuments = makeDocuments(["abcdef", "ghijkl", "mnopqr"], firstId=0)
    valDocuments = makeDocuments(["ghijkl", "stuvwx", "yzabcd"], firstId=500)
    for name, documents in [("train.parquet", trainDocuments), ("val.parquet", valDocuments)]:
        pq.write_table(pa.Table.from_pylist(documents), tmp_path / name)
    trainRows, trainUsed, _ = packSplit(iterParquetDocuments(tmp_path / "train.parquet"), encodeCharacters, 14, 7)
    trainHashes = frozenset(textHash(d["text"]) for d in trainUsed)
    valRows, valUsed, numSkipped = packSplit(iterParquetDocuments(tmp_path / "val.parquet"), encodeCharacters, 14, 7, trainHashes)
    saveSplit(tmp_path, "train", trainRows, [d["id"] for d in trainUsed])
    saveSplit(tmp_path, "val", valRows, [d["id"] for d in valUsed])
    assert numSkipped == 1
    assert verifySavedSplits(tmp_path, seqLen=7, minTrainTokens=14, minValTokens=14) == []


def test_verification_flags_shared_ids_missing_eos_and_too_few_tokens(tmp_path):
    rowsWithEos = np.array([[1, 2, EOS_ID, 3], [4, EOS_ID, 5, EOS_ID]], dtype=np.uint32)  # 3 documents
    saveSplit(tmp_path, "train", rowsWithEos, [1, 2, 3])
    saveSplit(tmp_path, "val", np.array([[1, 2, 3, 4]], dtype=np.uint32), [3, 7, 8])  # id 3 shared; no EOS for 3 documents
    problems = verifySavedSplits(tmp_path, seqLen=4, minTrainTokens=8, minValTokens=8)
    assert any("in both train and val" in problem for problem in problems)
    assert any(problem.startswith("val: 0 EOS tokens") for problem in problems)
    assert any(problem.startswith("val: 4 tokens") for problem in problems)
    assert not any(problem.startswith("train") for problem in problems)
