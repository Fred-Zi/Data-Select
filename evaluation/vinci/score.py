"""Score predictions in isolated, offline CPU workers and summarize benchmark metrics."""

import csv
import fcntl
import hashlib
import io
import json
import math
import os
from pathlib import Path
import shutil
import stat
from statistics import fmean
import subprocess
import tempfile
import uuid

RUNTIME = Path(__file__).resolve().with_name("score_runtime")
SPLIT_SIZES = {
    "chart600": 600,
    "chart1800": 1800,
    "svg": 1000,
    "web": 484,
    "plot": 100,
    "chem": 128,
}


def read(path):
    return json.loads(path.read_bytes())


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
        try:
            stream.write(text.encode("utf8") if isinstance(text, str) else text)
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    try:
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def save(path, value):
    write(path, json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def ensure_runtime(output_dir=None, *, backend=None, native_dir=None):
    """Select the scoring backend and verify offline execution and mount permissions."""
    if backend is None:
        if native_dir is not None:
            backend = "native"
        elif os.environ.get("VINCI_SCORER_SIF"):
            backend = "apptainer"
        elif os.environ.get("VINCI_SCORER_IMAGE"):
            backend = "docker"
        else:
            backend = "native"
    if backend == "native":
        if __package__:
            from .native_runtime import native_runtime
        else:
            from native_runtime import native_runtime
        return check_runtime(native_runtime(native_dir), output_dir)
    if native_dir is not None:
        raise ValueError("Set --native-dir only with the native scoring backend.")
    if backend == "apptainer":
        sif = os.environ.get("VINCI_SCORER_SIF")
        if not sif:
            raise ValueError("Set VINCI_SCORER_SIF to the local scorer SIF for Apptainer.")
        sif = Path(sif).expanduser().resolve(strict=True)
        if not shutil.which("apptainer"):
            raise RuntimeError("VINCI_SCORER_SIF requires the apptainer executable.")
        with sif.open("rb") as f:
            signature = hashlib.file_digest(f, "sha256").hexdigest()
        return check_runtime(("apptainer", str(sif), signature), output_dir)
    if backend != "docker":
        raise ValueError(f"Unknown scoring backend {backend!r}")
    if not shutil.which("docker"):
        raise RuntimeError(
            "Install Docker and start its daemon, or set VINCI_SCORER_SIF. See evaluation/vinci/SCORING.md."
        )
    signature = digest(
        b"".join(
            p.name.encode() + b"\0" + p.read_bytes()
            for p in sorted(RUNTIME.iterdir())
            if p.is_file()
        )
    )
    override = os.environ.get("VINCI_SCORER_IMAGE")
    tag = override or "vinci-eval-cpu:" + signature[:16]
    inspect = ["docker", "image", "inspect", "--format", "{{.Id}}", tag]
    found = subprocess.run(
        inspect, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
    )
    if found.returncode:
        if override:
            raise RuntimeError(
                f"Cannot inspect VINCI_SCORER_IMAGE {tag!r}. Pull or build it first. {found.stderr.strip()}"
            )
        subprocess.run(["docker", "build", "-t", tag, str(RUNTIME)], check=True)
    image_id = subprocess.check_output(inspect, text=True).strip()
    return check_runtime(("docker", image_id, image_id), output_dir)


def worker_file(path, size_limit):
    # Workers can create any file type in their own temporary workspace. Only copy regular files.
    fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
    with os.fdopen(fd, "rb") as f:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or not (0 < st.st_size <= size_limit):
            raise ValueError(f"Invalid worker output {path.name}")
        return f.read(size_limit + 1)


def run_worker(runtime, work, split):
    engine, target, _ = runtime
    name = "vinci-eval-" + uuid.uuid4().hex
    if engine == "docker":
        args = [
            "docker",
            "run",
            "--rm",
            "--name",
            name,
            "--network",
            "none",
            "--read-only",
            "--cap-drop",
            "ALL",
            "--security-opt",
            "no-new-privileges",
            "--pids-limit",
            "256",
            "--memory",
            "32g" if split == "web" else "8g",
            "--cpus",
            "2",
            "--shm-size",
            "256m",
            "--ulimit",
            "fsize=268435456:268435456",
            "--ulimit",
            "nofile=1024:1024",
            "--tmpfs",
            "/tmp:rw,nosuid,nodev,size=2g,mode=1777",
            "--user",
            f"{os.getuid()}:{os.getgid()}",
            "--log-driver",
            "none",
            "--volume",
            f"{work}:/work:rw",
            target,
            split,
        ]
    elif engine == "native":
        args = target.command(work, split)
    elif engine == "apptainer":
        # Do not propagate user/site bind mounts, home, CWD, API keys or host networking.
        args = [
            "apptainer",
            "exec",
            "--containall",
            "--cleanenv",
            "--net",
            "--network",
            "none",
            "--no-mount",
            "hostfs,bind-paths,cwd,home",
            "--bind",
            f"{work}:/work",
            "--pwd",
            "/work",
            target,
            "python",
            "/opt/runner/worker.py",
            split,
        ]
    else:
        raise ValueError(f"Unknown worker engine {engine!r}")
    env = None
    if engine == "native":
        env = {"PATH": os.defpath}
    elif engine == "apptainer":
        env = {k: os.environ[k] for k in ("PATH", "HOME", "TMPDIR") if k in os.environ}
    try:
        with tempfile.TemporaryFile() as log:
            finished = subprocess.run(
                args,
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=2100 if split == "web" else 600,
                env=env,
            )
            if finished.returncode:
                log.seek(max(0, log.tell() - 3000))
                raise RuntimeError(
                    f"{split} worker failed ({finished.returncode}): {log.read().decode(errors='replace')}"
                )
    except BaseException:
        if engine == "docker":
            subprocess.run(
                ["docker", "rm", "-f", name],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        raise
    result = json.loads(worker_file(work / "result.json", 1 << 20))
    png = None
    if split.startswith("chart") and result["execution"]:
        png = worker_file(work / "judge-render.png", 16 << 20)
        if not png.startswith(b"\x89PNG\r\n\x1a\n"):
            raise ValueError("Missing chart PNG from scorer")
    return result, png


def check_runtime(runtime, output_dir):
    scratch = None
    if output_dir is not None:
        scratch = Path(output_dir).resolve() / "scratch"
        scratch.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="vinci-preflight-", dir=scratch) as tmp:
        work = Path(tmp)
        (work / "response").write_text("smiles = 'C'\n")
        (work / "truth").write_text("C")
        metrics, _ = run_worker(runtime, work, "chem")
        if metrics.get("python_and_valid") != 1 or metrics.get("tanimoto") != 1:
            raise RuntimeError(
                f"Scoring worker failed its chemical reference check: {metrics}"
            )
    return runtime


def native_metrics(split, rows):
    names = {
        "chart600": ("execution_rate", "low_l", "high_l"),
        "chart1800": ("execution_rate", "low_l", "high_l"),
        "web": ("low_l", "high_l"),
        "svg": ("low_l", "high_l", "score"),
        "chem": ("execution_and_valid_smiles", "tanimoto_similarity"),
        "plot": ("render_success", "ems"),
    }[split]
    if split == "svg":
        rows = [r for r in rows if r["render"]]
    if not rows:
        return dict.fromkeys(names)

    def avg(*keys):
        return 100 * fmean(fmean(r[k] for k in keys) for r in rows)

    if split.startswith("chart"):
        values = [avg("execution"), avg("text", "layout", "type", "color"), None]
    elif split == "svg":
        values = [avg("low"), avg("high"), avg("score")]
    elif split == "web":
        values = [avg("block", "text", "position", "color"), avg("clip")]
    elif split == "chem":
        values = [avg("python_and_valid"), avg("tanimoto")]
    else:
        values = [avg("render"), avg("ems")]
    return dict(zip(names, values))


def write_reports(out):
    summaries = [read(p) for p in sorted((out / "reports").glob("*.json"))]
    save(out / "metrics.json", summaries)
    stream = io.StringIO()
    writer = csv.writer(stream)
    fields = ["split", "official_split_size", "requested", "scored"]
    writer.writerow([*fields, "metric_denominator", "metric", "value_percent"])
    for report in summaries:
        for metric, value in report["metrics_percent"].items():
            denom = (
                report["judge"]["rendered"]
                if metric == "high_l_rendered_only"
                else report["metric_denominator"]
            )
            writer.writerow([*(report[k] for k in fields), denom, metric, value])
    write(out / "metrics.csv", stream.getvalue())


def score(inputs, out, splits, limit=None, *, runtime=None):
    inputs, out = Path(inputs).resolve(), Path(out).resolve()
    if (
        not splits
        or set(splits) - SPLIT_SIZES.keys()
        or (limit is not None and limit <= 0)
    ):
        raise ValueError("Specify known splits and a positive sample limit.")
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".scoring.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        _score(runtime or ensure_runtime(out), inputs, out, splits, limit)


def _score(runtime, inputs, out, splits, limit):
    scratch = out / "scratch"
    scratch.mkdir(exist_ok=True)
    errors = []
    for split in splits:
        references = read(inputs / "references" / f"{split}.json")
        manifest = (inputs / f"{split}.json").read_bytes()
        all_rows = json.loads(manifest)
        if (
            len(all_rows) != SPLIT_SIZES[split]
            or {r["id"] for r in all_rows} != references.keys()
        ):
            raise ValueError(f"{split}: unexpected benchmark size or reference IDs")
        predictions = out / "predictions" / split
        generation = read(predictions / ".generation.json")
        if generation["split"] != split or generation[
            "input_manifest_sha256"
        ] != digest(manifest):
            raise ValueError(f"{split}: generated predictions use different inputs")
        run_signature = digest(json.dumps(generation, sort_keys=True).encode())
        rows = all_rows[:limit]
        completed = []
        scope = hashlib.sha256()
        for pos, row in enumerate(rows, 1):
            sid = row["id"]
            if not sid or sid in (".", "..") or Path(sid).name != sid:
                raise ValueError(f"Unexpected benchmark ID {sid!r}")
            error = out / "score_errors" / split / f"{sid}.json"
            try:
                completed.append(
                    score_one(
                        runtime,
                        inputs,
                        out,
                        split,
                        row,
                        references[sid],
                        run_signature,
                        scratch,
                    )
                )
                if split.startswith("chart"):
                    scope.update((out / "scores" / split / f"{sid}.json").read_bytes())
                error.unlink(missing_ok=True)
            except (
                ValueError,
                OSError,
                RuntimeError,
                subprocess.TimeoutExpired,
            ) as exc:
                save(error, dict(id=sid, error=str(exc)[-3000:]))
                errors.append(f"{split}/{sid}")
            if pos % 25 == 0 or pos == len(rows):
                print(
                    f"{split}: scored {len(completed)}/{pos}, requested {len(rows)}",
                    flush=True,
                )
        complete = len(completed) == len(rows)
        denom = (
            sum(r["render"] for r in completed) if split == "svg" else len(completed)
        )
        report = dict(
            split=split,
            official_split_size=SPLIT_SIZES[split],
            requested=len(rows),
            scored=len(completed),
            complete=complete,
            metric_denominator=denom,
            metrics_percent=native_metrics(split, completed if complete else []),
        )
        report_path = out / "reports" / f"{split}.json"
        if complete and split.startswith("chart"):
            report["native_scores_sha256"] = scope.hexdigest()
            previous = read(report_path) if report_path.exists() else {}
            if (
                previous.get("native_scores_sha256") == scope.hexdigest()
                and "judge" in previous
            ):
                report["judge"] = previous["judge"]
                for key in ("high_l", "high_l_rendered_only"):
                    report["metrics_percent"][key] = previous["metrics_percent"].get(
                        key
                    )
        save(report_path, report)
        write_reports(out)
    if errors:
        raise RuntimeError(
            f"{len(errors)} scoring errors; first: {errors[0]}. See {out / 'score_errors'} and rerun."
        )


def score_one(runtime, inputs, out, split, row, reference, run_signature, scratch):
    sid = row["id"]
    pred = out / "predictions" / split / f"{sid}.prediction.json"
    data = pred.read_bytes()
    reply = json.loads(data)
    image = (inputs / row["image"]).read_bytes()
    image_sha = digest(image)
    if (
        reply.get("id") != sid
        or not isinstance(reply.get("text"), str)
        or reply.get("run_signature") != run_signature
        or reply.get("image_sha256") != image_sha
    ):
        raise ValueError(f"{pred}: mismatched prediction, model, or input")
    sig = dict(
        scorer_sha256=digest(
            (runtime[2] + digest(Path(__file__).read_bytes())).encode()
        ),
        prediction_sha256=digest(data),
        reference_sha256=digest(reference.encode()),
        image_sha256=image_sha,
        prompt_sha256=digest(row["prompt"].encode()),
    )
    result = out / "scores" / split / f"{sid}.json"
    render = out / "renders" / split / f"{sid}.png"
    if result.exists():
        old = read(result)
        if (
            old.get("signature") == sig
            and old.get("id") == sid
            and (
                not old.get("render_sha256")
                or render.is_file()
                and digest(render.read_bytes()) == old["render_sha256"]
            )
        ):
            return old["metrics"]
    with tempfile.TemporaryDirectory(dir=scratch) as tmp:
        work = Path(tmp)
        (work / "ref").mkdir()
        (work / "out").mkdir()
        (work / "response").write_text(reply["text"])
        if split.startswith("chart"):
            (work / "ref" / f"{sid}.py").write_text(reference)
        elif split in ("svg", "plot"):
            (work / "input.png").write_bytes(image)
        elif split == "web":
            (work / "ref/site.html").write_text(reference)
            for subdir in ("ref", "out"):
                shutil.copyfile(inputs / "rick.jpg", work / subdir / "rick.jpg")
        elif split == "chem":
            (work / "truth").write_text(reference)
        metrics, png = run_worker(runtime, work, split)
    if not all(
        math.isfinite(v) for v in metrics.values() if isinstance(v, (float, int))
    ):
        raise ValueError(f"{split}/{sid}: non-finite metric")
    if png is not None:
        write(render, png)
    else:
        render.unlink(missing_ok=True)
    save(
        result,
        dict(
            id=sid,
            split=split,
            signature=sig,
            metrics=metrics,
            render_sha256=digest(png) if png else None,
        ),
    )
    return metrics
