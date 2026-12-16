"""Keep original Vinci image bytes and the exact user and assistant messages."""
import hashlib
from pathlib import Path


def convert(raw, stage: Path, key):
    image = raw["image"]
    prompt, answer = raw["user_content"], raw["assistant_content"]
    if not image or prompt.count("<image>") != 1 or not answer.strip():
        raise ValueError(f"Bad Vinci sample {key}")
    digest = hashlib.sha256(image).hexdigest()
    rel = Path("images") / digest[:2] / digest
    dest = stage / rel
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(image)
    return {"record_key": key, "images": [str(rel)], "messages": [
        {"role": "user", "content": prompt}, {"role": "assistant", "content": answer}]}
