#!/usr/bin/env python3
"""Rebuild one published selection as an ordered ms-swift SFT dataset."""
import argparse
import csv
import gzip
import hashlib
import json
import re
import sqlite3
import sys
import tempfile
from contextlib import closing
from pathlib import Path, PurePosixPath


DATASET_NAMES = {
    "QiushiSun/JanusCode-800K": "janus",
    "DocTron-Hub/VinciCoder-1.6M-SFT": "vinci",
}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_manifest(labels):
    metadata = json.loads(labels.with_name("metadata.json").read_text(encoding="utf-8"))
    files = metadata["files"]
    if isinstance(files, list):
        files = {item["file"]: item for item in files}
    if labels.name not in files:
        raise ValueError(f"{labels.name} is missing from its sibling metadata.json")
    entry = files[labels.name]
    if sha256(labels) != entry["sha256"]:
        raise ValueError(f"Wrong SHA-256 for {labels.name}")
    sources = metadata.get("datasets") or metadata["sources"]
    for info in sources.values():
        if info["repo"] not in DATASET_NAMES or not re.fullmatch("[0-9a-f]{40}", info["revision"]):
            raise ValueError(f"Unknown dataset or unpinned revision in {labels.parent}/metadata.json")
    return entry, sources


def index_labels(db, labels, entry, sources, limit):
    expected = entry.get("count", entry.get("selected"))
    if not isinstance(expected, int) or expected < 1:
        raise ValueError("Missing or empty published selection count")
    if limit is not None and not 1 <= limit <= expected:
        raise ValueError(f"--limit must be in [1, {expected}]")
    size = limit or expected
    db.execute("""CREATE TABLE labels (
        position INTEGER PRIMARY KEY, source TEXT, shard TEXT, row_no INTEGER, record_key TEXT,
        UNIQUE(source, shard, row_no), UNIQUE(record_key)
    )""")
    with gzip.open(labels, "rt", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        public_coords = "public_shard" in (reader.fieldnames or [])
        count = 0
        for count, row in enumerate(reader, start=1):
            if count > size:
                continue
            source = entry["dataset"] if public_coords else row["source"]
            shard = row["public_shard"] if public_coords else row["shard"]
            path = PurePosixPath(shard)
            row_no = int(row["public_row_0"] if public_coords else row["row_index"])
            if source not in sources or row_no < 0 or not row["record_key"]:
                raise ValueError(f"Invalid coordinate at selection line {count + 1}")
            if path.is_absolute() or ".." in path.parts or path.suffix != ".parquet":
                raise ValueError(f"Invalid public shard path: {shard}")
            if row.get("selected", "1") != "1":
                raise ValueError(f"Unexpected negative label at line {count + 1}")
            db.execute("INSERT INTO labels VALUES (?, ?, ?, ?, ?)",
                       (count, source, shard, row_no, row["record_key"]))
    if count != expected:
        raise ValueError(f"{labels.name} contains {count} rows, metadata declares {expected}")
    return size, expected


def selected_rows(parquet, wanted):
    """Decode selected row groups lazily. wanted is a DB cursor sorted by row number."""
    item = next(wanted, None)
    start = 0
    for group in range(parquet.num_row_groups):
        end = start + parquet.metadata.row_group(group).num_rows
        if item is None:
            return
        if item[0] < end:
            batch_start = start
            for batch in parquet.iter_batches(batch_size=16, row_groups=[group], use_threads=False):
                batch_end = batch_start + batch.num_rows
                while item is not None and item[0] < batch_end:
                    index, position, key = item
                    raw = batch.slice(index - batch_start, 1).to_pylist()[0]
                    yield position, key, raw
                    item = next(wanted, None)
                if item is None or item[0] >= end:
                    break
                batch_start = batch_end
        start = end
    if item is not None:
        raise ValueError(f"Requested row {item[0]} exceeds shard length {start}")


def materialize(db, sources, stage, dest, cache_dir, local_only):
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    from row_adapter import to_swift

    db.execute("CREATE TABLE samples (position INTEGER PRIMARY KEY, line TEXT NOT NULL)")
    image_dir = stage / "images"
    image_dir.mkdir()
    shard_counts = []
    for source, shard, count in db.execute("SELECT source, shard, count(*) FROM labels GROUP BY source, shard"):
        info = sources[source]
        print(f"{info['repo']} {shard} ({count} selected)", file=sys.stderr, flush=True)
        path = hf_hub_download(repo_id=info["repo"], repo_type="dataset", revision=info["revision"],
                               filename=shard, cache_dir=cache_dir, local_files_only=local_only)
        wanted = db.execute("SELECT row_no, position, record_key FROM labels WHERE source=? AND shard=? ORDER BY row_no",
                            (source, shard))
        with pq.ParquetFile(path, pre_buffer=False) as parquet:
            for pos, key, raw in selected_rows(parquet, wanted):
                sample = to_swift(raw, DATASET_NAMES[info["repo"]], image_dir, key)
                # The stage directory disappears at publication. Swift consumes paths
                # relative to the training process, so persist absolute final paths.
                sample["images"] = [str(dest / Path(path).relative_to(stage)) for path in sample["images"]]
                line = json.dumps(sample, ensure_ascii=False, separators=(",", ":"))
                db.execute("INSERT INTO samples VALUES (?, ?)", (pos, line))
        shard_counts.append({"repo": info["repo"], "revision": info["revision"],
                             "shard": shard, "selected": count})
    return shard_counts


def prepare(labels, dest, limit=None, cache_dir=None, local_only=False):
    labels = labels.resolve(strict=True)
    dest = dest.absolute()
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(f"Output already exists: {dest}. Use its train.jsonl or choose a new directory.")
    dest.parent.mkdir(parents=True, exist_ok=True)
    entry, sources = read_manifest(labels)
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".prepare-") as temp:
        stage = Path(temp) / "subset"
        stage.mkdir()
        # Disk-backed staging keeps uncompressed row payloads out of RAM while
        # shards are read once and the original selection order is restored.
        with closing(sqlite3.connect(Path(temp) / "order.sqlite")) as db:
            db.execute("PRAGMA journal_mode=OFF")
            count, full_count = index_labels(db, labels, entry, sources, limit)
            shards = materialize(db, sources, stage, dest, cache_dir, local_only)
            with (stage / "train.jsonl").open("w", encoding="utf-8") as stream:
                written = 0
                for written, (position, line) in enumerate(
                    db.execute("SELECT position, line FROM samples ORDER BY position"), start=1
                ):
                    if position != written:
                        raise ValueError(f"Missing selection position {written}")
                    stream.write(line + "\n")
                if written != count:
                    raise ValueError(f"Expected {count} rows, materialized {written}")
        result = {"labels": labels.name, "labels_sha256": entry["sha256"], "full_count": full_count,
                  "count": count, "limit": limit, "shards": shards, "train_sha256": sha256(stage / "train.jsonl")}
        (stage / "prepared.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        stage.rename(dest)
    print(f"Prepared {count} samples at {dest / 'train.jsonl'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", required=True, type=Path, help="One .tsv.gz from the selection-labels bundle")
    parser.add_argument("--output-dir", required=True, type=Path, help="New directory for train.jsonl and images")
    parser.add_argument("--cache-dir", type=Path, help="Hugging Face Hub cache directory")
    parser.add_argument("--limit", type=int, help="Prepare only the first N selection entries (smoke run)")
    parser.add_argument("--local-only", action="store_true", help="Read pinned files from the Hub cache offline")
    args = parser.parse_args()
    prepare(args.labels, args.output_dir, args.limit, args.cache_dir, args.local_only)


if __name__ == "__main__":
    main()
