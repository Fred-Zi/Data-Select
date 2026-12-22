#!/usr/bin/env python3
"""Restore the branch selection in rank order from pinned VinciCoder Parquet files."""
import argparse
import csv
import gzip
import hashlib
import json
import os
import re
import sqlite3
import sys
import tempfile
from contextlib import closing
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_METHOD = (ROOT / "assets/default-method.txt").read_text().strip()
LABELS = Path("work/vinci30-labels") / DEFAULT_METHOD / "vinci.tsv.gz"
SHARDS = json.loads((ROOT / "assets/shards.json").read_bytes())


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_manifest(labels):
    metadata = json.loads(labels.with_name("metadata.json").read_text(encoding="utf-8"))
    entry = metadata["files"][labels.name]
    if sha256(labels) != entry["sha256"]:
        raise ValueError(f"Wrong SHA-256 for {labels.name}")
    denominator = metadata["budget_population"]
    cuts = [(denominator * i + 5) // 10 for i in (1, 2, 3)]
    if cuts[-1] > metadata["population"]:
        raise ValueError("Selection budget exceeds available candidates")
    if metadata["cumulative"] != cuts or cuts[-1] != entry["count"]:
        raise ValueError("Incorrect cumulative selection sizes")
    entry["cumulative"] = cuts
    sources = metadata["sources"]
    if list(sources) != ["vinci"] or sources["vinci"] != {
        "repo": "DocTron-Hub/VinciCoder-1.6M-SFT", "revision": "974a038fb6f695e7a935112d4df430926fc468b3"
    }:
        raise ValueError("Expected the pinned VinciCoder source")
    return entry, sources


def index_labels(db, labels, entry, sources, limit):
    expected = entry["count"]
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
        count = 0
        for count, row in enumerate(reader, start=1):
            source, shard, row_no = row["source"], row["shard"], int(row["row_index"])
            if (source != "vinci" or shard not in SHARDS or not 0 <= row_no < SHARDS[shard]["nrows"]
                    or int(row["selection_rank"]) != count
                    or int(row["band_end_percent"]) != 10 * (1 + sum(count > k for k in entry["cumulative"]))):
                raise ValueError(f"Invalid coordinate or rank at row {count}")
            info = sources[source]
            canonical = json.dumps([info["repo"], info["revision"], shard, row_no], separators=(",", ":"))
            if hashlib.sha256(canonical.encode()).hexdigest() != row["record_key"]:
                raise ValueError(f"Wrong record key at row {count}")
            if count > size:
                continue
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


def local_shard(raw_dirs, info, shard, *, missing_ok=False):
    repo = info["repo"]
    revision = info["revision"]
    repo_name = repo.split("/")[1]
    source_name = repo_name.split("-")[0]
    snapshot_dir = Path("snapshots") / revision
    roots = []
    for root in raw_dirs:
        roots.extend([root, root / repo_name, root / source_name, root / repo,
                      root / snapshot_dir, root / ("datasets--" + repo.replace("/", "--")) / snapshot_dir])

    matches = {}
    for dataset_root in dict.fromkeys(roots):
        path = dataset_root / shard
        if not path.is_file():
            continue
        snapshot = dataset_root / "snapshot.json"
        if snapshot.is_file():
            provenance = json.loads(snapshot.read_text())
            for field in ("repo", "revision"):
                if field in provenance and provenance[field] != info[field]:
                    raise ValueError(f"{snapshot}: expected {field} {info[field]} for {shard}")
        if (dataset_root.parent.name == "snapshots" and re.fullmatch(r"[0-9a-f]{40}", dataset_root.name)
                and dataset_root.name != revision):
            raise ValueError(f"{dataset_root}: expected revision {revision} for {shard}")
        metadata = dataset_root / ".cache/huggingface/download" / (shard + ".metadata")
        if metadata.is_file():
            with metadata.open() as stream:
                commit = stream.readline().strip()
            if re.fullmatch(r"[0-9a-f]{40}", commit) and commit != revision:
                raise ValueError(f"{metadata}: expected revision {revision} for {shard}, got {commit}")
        stat = path.stat()
        matches[(stat.st_dev, stat.st_ino)] = path
    if not matches:
        if missing_ok:
            return None
        arrow = next((root for root in roots if (root / "train/state.json").is_file()
                      or (root / "state.json").is_file()), None)
        hint = f" Detected a save_to_disk Arrow dataset at {arrow}." if arrow else ""
        supplied = ", ".join(map(str, raw_dirs))
        raise FileNotFoundError(f"--raw-dir: missing {repo}@{revision}/{shard} under {supplied}.{hint} "
                                "Use the original Parquet shards named in the labels.")
    if len(matches) > 1:
        raise ValueError(f"--raw-dir: multiple files match {repo}/{shard}: {', '.join(map(str, matches.values()))}")
    return next(iter(matches.values()))


def materialize(db, sources, stage, cache_dir, local_only, raw_dirs, *, missing_ok=False):
    import pyarrow.parquet as pq
    from row_adapter import convert

    db.execute("CREATE TABLE samples (position INTEGER PRIMARY KEY, line TEXT NOT NULL)")

    groups = db.execute("SELECT source, shard, count(*) FROM labels GROUP BY source, shard").fetchall()
    paths = {}
    if raw_dirs:
        paths = {(source, shard): local_shard(raw_dirs, sources[source], shard, missing_ok=missing_ok)
                 for source, shard, _ in groups}

    shard_counts = []
    for source, shard, count in groups:
        info = sources[source]
        path = paths.get((source, shard))
        if path is not None:
            print(f"Reading local Parquet: {path} ({count} selected)", file=sys.stderr, flush=True)
        else:
            from huggingface_hub import hf_hub_download

            print(f"{info['repo']} {shard} ({count} selected)", file=sys.stderr, flush=True)
            path = hf_hub_download(repo_id=info["repo"], repo_type="dataset", revision=info["revision"],
                                   filename=shard, cache_dir=cache_dir, local_files_only=local_only)
        wanted = db.execute("SELECT row_no, position, record_key FROM labels WHERE source=? AND shard=? ORDER BY row_no",
                            (source, shard))
        if sha256(Path(path)) != SHARDS[shard]["sha256"]:
            raise ValueError(f"Incomplete or changed shard: {path}")
        with pq.ParquetFile(path, pre_buffer=False) as parquet:
            for pos, key, raw in selected_rows(parquet, wanted):
                sample = convert(raw, stage, key)
                line = json.dumps(sample, ensure_ascii=False, separators=(",", ":"))
                db.execute("INSERT INTO samples VALUES (?, ?)", (pos, line))
        shard_counts.append({"repo": info["repo"], "revision": info["revision"],
                             "shard": shard, "selected": count})
    return shard_counts


def prepare(labels, dest, limit=None, cache_dir=None, local_only=False, raw_dirs=()):
    labels = labels.resolve(strict=True)
    dest = dest.absolute()
    local_dirs = []
    missing_dirs = []
    for raw in raw_dirs:
        if not raw:
            continue
        path = Path(raw).expanduser().absolute()
        if path.is_dir():
            local_dirs.append(path)
        elif path.exists():
            raise NotADirectoryError(f"--raw-dir expects a directory: {path}")
        else:
            missing_dirs.append(path)
    if missing_dirs:
        fallback = "the offline Hub cache" if local_only else "the Hub cache, downloading missing shards"
        print(f"Missing --raw-dir: {', '.join(map(str, missing_dirs))}. "
              f"For shards unavailable locally, using {fallback}.", file=sys.stderr, flush=True)
    if (dest / "prepared.json").is_file():
        receipt = json.loads((dest / "prepared.json").read_bytes())
        entry, _ = read_manifest(labels)
        if (receipt["labels_sha256"] != entry["sha256"] or receipt["limit"] != limit
                or sha256(dest / "train.jsonl") != receipt["train_sha256"]):
            raise ValueError(f"Prepared dataset does not match this selection: {dest}")
        print(f"Reusing {dest}")
        return
    if dest.is_symlink() or (dest.exists() and (not dest.is_dir() or any(dest.iterdir()))):
        raise FileExistsError(f"Expected a new or empty output directory: {dest}. Reuse its train.jsonl if prepared.")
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
            shards = materialize(db, sources, stage, cache_dir, local_only, local_dirs,
                                 missing_ok=bool(missing_dirs) or not local_only)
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
    parser.add_argument("--labels", default=LABELS, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path, help="New or empty directory for train.jsonl and images")
    parser.add_argument("--raw-dir", action="append", default=[], metavar="PATH",
                        help="Local Parquet directory or parent (repeatable). If a directory is missing, "
                             "use the Hub cache for unavailable shards and download them unless --local-only.")
    parser.add_argument("--cache-dir", type=Path, help="Hugging Face Hub cache directory")
    parser.add_argument("--limit", type=int, help="Prepare only the first N selection entries (smoke run)")
    parser.add_argument("--local-only", action="store_true", help="Read pinned files from the Hub cache offline")
    args = parser.parse_args()
    if args.local_only:
        os.environ["HF_HUB_OFFLINE"] = "1"
    prepare(args.labels, args.output_dir, args.limit, args.cache_dir, args.local_only, args.raw_dir)


if __name__ == "__main__":
    main()
