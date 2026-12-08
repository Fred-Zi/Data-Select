"""Validate the frozen Janus visual pool against the image bytes consumed by joint SFT."""
import hashlib
import io
import json
import math
import sqlite3
from collections import Counter
from datetime import datetime
from pathlib import Path

from PIL import Image
from joint_data import JointRows


def read(path):
    return json.loads(Path(path).read_bytes())


def check(condition, message):
    if not condition:
        raise ValueError(message)


def main():
    rows = JointRows()
    plan = read("adapters/joint/training_plan.json")
    check(rows.signature == plan["id_hash"], "training plan ID mismatch")
    sources = read("configs/shards.json")
    catalog = sqlite3.connect("file:index/catalog.sqlite?mode=ro", uri=True)
    selection = read("progress/selection.json")
    listed = {}
    for pool in ("janus", "vinci"):
        path = Path("selected_ids") / f"{pool}.jsonl"
        with path.open("rb") as f:
            check(hashlib.file_digest(f, "sha256").hexdigest() == selection[pool]["selected_sha256"], pool)
        with path.open() as f:
            ids = {r["record_key"] for r in map(json.loads, f) if r["source"] == pool}
        expected = {k for k, (si, _) in rows.meta.items() if sources[si]["pool"] == pool}
        check(ids == expected and len(ids) == selection[pool]["K"], pool + " training ID mismatch")
        listed[pool] = len(ids)
    eligible, missing = catalog.execute("""
        select count(*), sum(case when json_array_length(images)>0 then 0 else 1 end)
        from records join shards using(si) where pool='janus' and tag not like 'excluded:%'
    """).fetchone()
    check(eligible == selection["janus"]["N"] and missing == 0, "Janus candidate pool contains nonvisual records")
    tasks, counts = Counter(), Counter()
    for key, si, image_json, tag, score in catalog.execute("""
        select k,si,images,tag,score from records join shards using(si)
        where pool='janus' and sel=1 order by si,i
    """):
        sample = rows[key]
        images = sample["_image_bytes"]
        hashes = [hashlib.sha256(data).hexdigest() for data in images]
        check(images and sample["source"] == "janus" and hashes == sample["images"] == json.loads(image_json), key)
        check(sum(m["content"].count("<image>") for m in sample["messages"]) == len(images), key)
        check(tag == "supported" and score is not None and math.isfinite(score), key)
        for data in images:
            with Image.open(io.BytesIO(data)) as im:
                im.load()
                check(min(im.size)>0, key)
        counts[len(images)] += 1
        tasks[Path(sources[si]["path"]).stem.split("-000")[0]] += 1
    check(sum(counts.values()) == listed["janus"], "incomplete image audit")
    data = {
        "verified_at": datetime.now().astimezone().isoformat(),
        "janus_eligibility": "仅纳入含原生输入图像的合格 Janus 训练样本。以合格视觉池为配额分母，本次全部入选样本均有真实 ScalSelect 分数。",
        "janus_eligible": eligible, "janus_eligible_without_images": missing,
        "janus_selected_by_task": tasks, "janus_selected_by_image_count": counts,
        "janus_verified_image_blobs": sum(n*c for n,c in counts.items()),
        "counts": listed, "joint_unique": len(rows.chosen), "trainer_id_hash": rows.signature,
        "selected_ids": {p: {"path": "selected_ids/" + p + ".jsonl", "sha256": v["selected_sha256"]} for p,v in selection.items()},
    }
    dest = Path("manifests/training_dataset.json")
    dest.parent.mkdir(exist_ok=True)
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False)+"\n")
    tmp.replace(dest)
    print(json.dumps(data, ensure_ascii=False))


if __name__ == "__main__":
    main()
