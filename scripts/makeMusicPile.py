# AI generated script to build the musicpile finetuning data
"""Build the MusicPile fine-tuning data (the second fine-tuning task): text packed into 1024-token rows.

Watts et al. (2026, Section 3.1 and Appendix C.2) fine-tune on MusicPile (Yuan et al. 2024) with the same
protocol as StarCoder: min(dataset size, 10M) tokens. Their data code (new_utils/tokenize_data.py) treats
MusicPile's `text` field as raw text: each document becomes EOS + text + EOS, packed end to end, with loss
on every text token and no chat template. MusicPile's chat-style documents ("Human: ... </s> Assistant:
...") therefore stay literal text; "</s>" tokenizes as ordinary characters, not as our EOS (id 100257).
This script follows scripts/make_starcoder.py: same tokenizer, EOS after each document, packing via
src/data.py, seq-len 1024.

Choices Watts et al. don't state, and why:
- Which documents. MusicPile has one split ("train") in 29 parquet files, each already a random mix of
  all 19 sources. Train = the first documents of the first file, validation = the first documents of the
  last file, so no document can be in both (as for StarCoder). The info JSON records the source mix of
  each split, to check that they match.
- Exact duplicates. MusicPile repeats some texts. Validation skips any document whose text also appears
  in the training slice, so validation loss never scores text the model was trained on.
- Validation size: 1M tokens, as for StarCoder (Watts cut a validation reserve from the same stream).
- Files are pinned to one dataset commit (MUSICPILE_REVISION) so a rerun reads the same bytes.

Reads parquet files downloaded to disk with pyarrow, not `datasets` streaming: streaming crashed or hung
at interpreter exit in scripts/make_starcoder.py (pyarrow issue 45214).

Outputs: data/musicpile_{train,val}.npy (rows), .json (description), _docids.npy (MusicPile `id` of
every document used, for the disjointness check).

Usage (run from the repo root):
    python -m scripts.makeMusicPile                          # 10M train + 1M val tokens -> data/
    python -m scripts.makeMusicPile --verify-only            # re-check saved files; exit code 1 if wrong
"""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from src.data import pack_documents, save_rows

REPO = "m-a-p/MusicPile"
MUSICPILE_REVISION = "5930bd7199ddead76ab540901e2187ea4e5fc6a7"  # dataset commit read on 2026-12-10
TRAIN_FILE = "data/train-00000-of-00029-c970d37a6b73b15e.parquet"
VAL_FILE = "data/train-00028-of-00029-a5e0df9ad84685a9.parquet"
TOKENIZER = "allenai/dolma2-tokenizer"
EOS_ID = 100257  # <|endoftext|> in the dolma2 tokenizer, the models' pretraining EOS
VOCAB_SIZE = 100278  # token ids must be below this


def iterParquetDocuments(parquetPath): # yields {"id", "text", "src"} per document, in file order, without loading the whole file
    for batch in pq.ParquetFile(parquetPath).iter_batches(batch_size=1024, columns=["id", "text", "src"]):
        yield from batch.to_pylist()


def textHash(text): # short fingerprint of a document's text, to find exact duplicates across splits
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def packSplit(documents, encode, maxTokens, seqLen, excludedHashes=frozenset()): # (rows, usedDocuments, numSkipped)
    """documents: iterable of {"id", "text", "src"}; encode: text -> list of token ids (no special tokens).
    Documents whose text hash is in excludedHashes are skipped and counted in numSkipped. usedDocuments
    lists every document with at least one token in the rows; only the last one may be cut off before its EOS."""
    readDocuments = []
    startOffsets = []  # where each read document starts in the packed token stream
    numSkipped = 0

    def tokenLists():  # lazy, so pack_documents decides how many documents are read
        nonlocal numSkipped
        streamLength = 0
        for document in documents:
            if textHash(document["text"]) in excludedHashes:
                numSkipped += 1
                continue
            tokens = encode(document["text"])
            readDocuments.append(document)
            startOffsets.append(streamLength)
            streamLength += len(tokens) + 1  # + 1 for the EOS pack_documents appends
            yield tokens

    rows, numDocs = pack_documents(tokenLists(), EOS_ID, seqLen, maxTokens)
    assert numDocs == len(readDocuments)
    # pack_documents drops the incomplete last row, which can drop whole short documents read last
    usedDocuments = [document for document, start in zip(readDocuments, startOffsets) if start < rows.size]
    return rows, usedDocuments, numSkipped


def splitInfo(fileName, splitName, usedDocuments, numSkippedDuplicates): # small JSON-able description of one split
    return {
        "source": REPO, "revision": MUSICPILE_REVISION, "file": fileName, "split": splitName, "tokenizer": TOKENIZER,
        "numDocuments": len(usedDocuments),
        "numSkippedDuplicates": numSkippedDuplicates,
        "sourceMix": dict(Counter(document["src"] for document in usedDocuments).most_common()),
    }


def verifySavedSplits(outDir, seqLen, minTrainTokens, minValTokens): # list of problems found in the saved files ([] = all good)
    problems = []
    rowsBySplit = {split: np.load(Path(outDir) / f"musicpile_{split}.npy") for split in ["train", "val"]}
    docIdsBySplit = {split: np.load(Path(outDir) / f"musicpile_{split}_docids.npy") for split in ["train", "val"]}
    for split, minTokens in [("train", minTrainTokens), ("val", minValTokens)]:
        rows = rowsBySplit[split]
        if rows.dtype != np.uint32 or rows.ndim != 2 or rows.shape[1] != seqLen:
            problems.append(f"{split}: expected uint32 rows of {seqLen} tokens, got {rows.dtype} {rows.shape}")
            continue
        if rows.size < minTokens:
            problems.append(f"{split}: {rows.size:,} tokens, expected at least {minTokens:,}")
        if rows.max() >= VOCAB_SIZE:
            problems.append(f"{split}: token id {rows.max()} is outside the vocabulary")
        # Every packed document ends with EOS (the last one may be cut off before it). More EOS tokens are
        # allowed: a literal "<|endoftext|>" inside a web document also tokenizes as EOS, as in Watts et al.'s tokenizer
        numEos = int((rows == EOS_ID).sum())
        if numEos < len(docIdsBySplit[split]) - 1:
            problems.append(f"{split}: {numEos} EOS tokens for {len(docIdsBySplit[split])} documents")
    sharedIds = np.intersect1d(docIdsBySplit["train"], docIdsBySplit["val"])
    if len(sharedIds) > 0:
        problems.append(f"{len(sharedIds)} document ids are in both train and val, e.g. {sharedIds[:5]}")
    return problems


def buildSplits(args): # downloads the two parquet files, tokenizes, packs and saves train and val
    # Imported here so --verify-only and the tests don't pay for loading transformers
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(TOKENIZER, model_max_length=10**9)
    assert tok.eos_token_id == EOS_ID, f"tokenizer EOS is {tok.eos_token_id}, expected {EOS_ID}"
    encode = lambda text: tok(text, add_special_tokens=False)["input_ids"]

    trainHashes = frozenset()
    for splitName, fileName, maxTokens in [("train", TRAIN_FILE, args.train_tokens), ("val", VAL_FILE, args.val_tokens)]:
        # Train is built first, so val can skip any document whose text is in train
        localPath = hf_hub_download(REPO, fileName, repo_type="dataset", revision=MUSICPILE_REVISION,
                                    local_dir=args.download_dir)
        rows, usedDocuments, numSkipped = packSplit(iterParquetDocuments(localPath), encode, maxTokens, args.seq_len, trainHashes)
        if splitName == "train":
            trainHashes = frozenset(textHash(document["text"]) for document in usedDocuments)
        info = splitInfo(fileName, splitName, usedDocuments, numSkipped)
        print(f"{splitName}: {info['numDocuments']} documents from {fileName}, {numSkipped} duplicates of train skipped")
        print(f"  source mix: {info['sourceMix']}")
        save_rows(rows, f"{args.out_dir}/musicpile_{splitName}.npy", info=info)
        np.save(f"{args.out_dir}/musicpile_{splitName}_docids.npy", np.array([d["id"] for d in usedDocuments], dtype=np.int64))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-tokens", type=int, default=10_000_000)
    parser.add_argument("--val-tokens", type=int, default=1_000_000)
    parser.add_argument("--seq-len", type=int, default=1024)
    parser.add_argument("--out-dir", default="data")
    parser.add_argument("--download-dir", default="data/musicpile_raw", help="where the two parquet files are saved")
    parser.add_argument("--verify-only", action="store_true", help="only check the saved files")
    args = parser.parse_args()

    if not args.verify_only:
        buildSplits(args)
    # A full row is kept only if complete, so at most seqLen - 1 tokens below each target are lost
    problems = verifySavedSplits(args.out_dir, args.seq_len, args.train_tokens - args.seq_len + 1, args.val_tokens - args.seq_len + 1)
    for problem in problems:
        print(f"PROBLEM: {problem}")
    if problems:
        raise SystemExit(f"{len(problems)} problem(s) in the saved MusicPile files; rerun scripts.makeMusicPile")
    print("verified: shapes, token counts, vocabulary range, an EOS after every document, train/val document ids disjoint")
