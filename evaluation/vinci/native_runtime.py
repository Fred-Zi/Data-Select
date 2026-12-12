"""Run the CPU scorer in a fresh, offline Linux user namespace for each sample."""

from dataclasses import dataclass, field
import fcntl
import hashlib
import json
import os
from pathlib import Path
import resource
import shutil
import subprocess
import sys
from typing import BinaryIO

RUNTIME = Path(__file__).resolve().with_name("score_runtime")
DEFAULT_ROOT = RUNTIME.parents[2] / "work/vinci-eval/native"
SETUP = "python scripts/setup_vinci_native.py"


@dataclass(frozen=True)
class NativeScorer:
    root: Path
    venv: Path
    base_prefix: Path
    bwrap: str
    tex_bin: Path | None
    lease: BinaryIO = field(repr=False, compare=False)

    def command(self, work, split):
        args = [
            self.bwrap, "--unshare-all", "--unshare-net", "--die-with-parent",
            "--new-session", "--cap-drop", "ALL", "--clearenv",
            "--dev", "/dev", "--proc", "/proc", "--tmpfs", "/tmp",
        ]
        # Reproduce both merged-/usr and traditional Linux layouts. Only mount runtime
        # directories, never the host root, home directory, current checkout or /run.
        for dirname in ("bin", "sbin", "lib", "lib64"):
            path = Path("/") / dirname
            if path.is_symlink():
                args.extend(("--symlink", os.readlink(path), str(path)))
            elif path.is_dir():
                args.extend(("--ro-bind", str(path), str(path)))
        for path in (
            "/usr/bin", "/usr/sbin", "/usr/lib", "/usr/lib64", "/usr/libexec", "/usr/share",
            "/etc/fonts", "/etc/ld.so.cache", "/etc/alternatives", "/etc/texmf",
            "/var/lib/texmf", "/var/cache/fontconfig",
        ):
            args.extend(("--ro-bind-try", path, path))
        # A python -m venv may symlink to a separate Conda or /usr/local Python.
        # Its interpreter needs its original absolute path and standard library.
        if self.base_prefix not in (self.venv, Path("/usr")):
            for name in ("bin", "lib", "lib64"):
                path = str(self.base_prefix / name)
                args.extend(("--ro-bind-try", path, path))
        args.extend(("--ro-bind", str(self.venv), str(self.venv)))
        args.extend(("--ro-bind", str(self.root / "assets"), "/opt/vinci"))
        args.extend(("--ro-bind", str(self.root / "browsers"), "/opt/browsers"))
        for name in ("worker.py", "web_blocks.py"):
            args.extend(("--ro-bind", str(RUNTIME / name), "/opt/runner/" + name))
        search_path = [str(self.venv / "bin"), "/usr/bin", "/bin"]
        if self.tex_bin:
            args.extend(("--ro-bind", str(self.root / "texlive"), "/opt/native-tex"))
            search_path.insert(0, str(Path("/opt/native-tex") / self.tex_bin))
        env = {
            "PATH": os.pathsep.join(search_path), "HOME": "/tmp", "USER": "worker",
            "LOGNAME": "worker", "LANG": "C.UTF-8", "MPLBACKEND": "Agg",
            "MPLCONFIGDIR": "/tmp/mpl", "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONHASHSEED": "42", "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1", "PLAYWRIGHT_BROWSERS_PATH": "/opt/browsers",
            "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
            "TORCH_HOME": "/opt/vinci/models/torch", "PROJECT_PATH": "/work",
            "PYTHONPATH": "/opt/vinci/ChartMimic/chart2code:/opt/vinci/ChartMimic:/opt/vinci/Design2Code",
        }
        for key, value in env.items():
            args.extend(("--setenv", key, value))
        args.extend(("--bind", str(work), "/work", "--chdir", "/work", "--remount-ro", "/"))
        # Chromium reserves a large virtual address range. Aggregate RAM/CPU limits
        # come from the job's cgroup. These limits apply per process within it.
        args.extend(("--", "/usr/bin/prlimit"))
        limits = {
            "cpu": (resource.RLIMIT_CPU, 1800 if split == "web" else 480),
            "fsize": (resource.RLIMIT_FSIZE, 256 * 1024**2),
            "nofile": (resource.RLIMIT_NOFILE, 1024),
            "as": (resource.RLIMIT_AS, 8 * 1024**4 if split == "web" else 30 * 1024**3),
        }
        for name, (kind, ceiling) in limits.items():
            soft, _ = resource.getrlimit(kind)
            capped = ceiling if soft == resource.RLIM_INFINITY else min(soft, ceiling)
            args.append(f"--{name}={capped}")
        args.extend(("--", str(self.venv / "bin/python"), "/opt/runner/worker.py", split))
        return args


def file_digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def native_runtime(native_dir=None):
    root = Path(native_dir or os.environ.get("VINCI_NATIVE_ROOT") or DEFAULT_ROOT).expanduser().resolve()
    manifest = root / "native-runtime.json"
    if not manifest.is_file():
        setup = RUNTIME.parents[2] / "scripts/setup_vinci_native.py"
        print(f"Preparing native CPU scorer at {root}", flush=True)
        env = os.environ.copy()
        for key in ("VINCI_JUDGE_API_KEY", "POIXE_API_KEY", "OPENAI_API_KEY"):
            env.pop(key, None)
        install = subprocess.run([sys.executable, str(setup), "--prefix", str(root), "--if-missing"], env=env)
        if install.returncode or not manifest.is_file():
            raise RuntimeError(f"Native setup did not complete at {root}. See the installer output above.")
    # Keep installation/repairs from changing assets or Python beneath an active run.
    # A copied read-only installation can reuse the lock file created during setup.
    lock_file = root / ".setup.lock"
    lease = lock_file.open("rb" if lock_file.is_file() else "a+b")
    try:
        fcntl.flock(lease, fcntl.LOCK_SH)
        return validated_runtime(root, lease)
    except BaseException:
        lease.close()
        raise


def validated_runtime(root, lease):
    manifest = root / "native-runtime.json"
    metadata = json.loads(manifest.read_bytes())
    if metadata.get("schema") != 1:
        raise ValueError(f"Unsupported native runtime manifest at {manifest}. Rerun {SETUP}.")
    bundled = root / "bin/bwrap"
    bwrap = shutil.which("bwrap", path=os.defpath) or (str(bundled) if os.access(bundled, os.X_OK) else None)
    if not bwrap or not Path("/usr/bin/prlimit").is_file():
        raise RuntimeError("Native scoring requires bubblewrap (bwrap) and util-linux (prlimit). See evaluation/vinci/SCORING.md.")
    recipes = {"assets.json", "requirements.txt", "web-indent.patch", "web_screenshot.py"}
    screenshot = "Design2Code/Design2Code/metrics/screenshot_single.py"
    upstream = json.loads((RUNTIME / "assets.json").read_bytes())
    expected_assets = set(upstream) | {screenshot}
    if set(metadata.get("recipe_sha256", {})) != recipes or set(metadata.get("asset_sha256", {})) != expected_assets:
        raise ValueError(f"Incomplete native scoring manifest at {manifest}. Rerun {SETUP}.")
    for name, expected in metadata["recipe_sha256"].items():
        if file_digest(RUNTIME / name) != expected:
            raise ValueError(f"Native scoring recipe changed ({name}). Rerun {SETUP}.")
    for name, expected in metadata["asset_sha256"].items():
        asset = (root / "assets" / name).resolve(strict=True)
        if not asset.is_relative_to(root / "assets") or file_digest(asset) != expected:
            raise ValueError(f"Native scoring asset changed ({name}). Rerun {SETUP}.")
    tex_bin = None
    if metadata.get("tex_bin"):
        tex_bin = Path(metadata["tex_bin"]).relative_to("texlive")
        if tex_bin.is_absolute() or ".." in tex_bin.parts or not (root / "texlive" / tex_bin).is_dir():
            raise ValueError(f"Invalid TeX bin directory in {manifest}")
    venv = (root / "venv").resolve(strict=True)
    registry = venv / "lib/python3.11/site-packages/playwright/driver/package/browsers.json"
    browsers = json.loads(registry.read_bytes())["browsers"]
    revision = next(b["revision"] for b in browsers if b["name"] == "chromium-headless-shell")
    directory = "chromium_headless_shell-" + revision
    chromium = root / "browsers" / directory / "chrome-linux/headless_shell"
    if directory not in metadata.get("browser", []) or not chromium.is_file() or not os.access(chromium, os.X_OK):
        raise ValueError(f"Missing prepared Chromium headless shell at {chromium}. Rerun {SETUP}.")
    # Inspect the installed environment rather than trusting an activated shell or
    # reusing a stale package inventory after someone upgrades the scoring venv.
    info_cmd = [
        str(venv / "bin/python"), "-I", "-c",
        "import importlib.metadata as m,json,sys;"
        "print(json.dumps([sys.base_prefix,sys.version,sorted((p.metadata['Name'],p.version) for p in m.distributions())]))",
    ]
    info = json.loads(subprocess.check_output(info_cmd, env={"PATH": os.defpath}, text=True))
    spec = NativeScorer(root, venv, Path(info[0]).resolve(), bwrap, tex_bin, lease)
    fingerprint = hashlib.sha256()
    for value in (metadata, info[1:]):
        fingerprint.update(json.dumps(value, sort_keys=True).encode())
    for path in (Path(__file__), RUNTIME / "worker.py", RUNTIME / "web_blocks.py"):
        fingerprint.update(path.read_bytes())
    # Chromium, TeX and host renderers can change independently of the Python venv.
    fingerprint.update(file_digest(chromium).encode())
    dirs = [str(venv / "bin"), "/usr/bin", "/bin"]
    if tex_bin:
        dirs.insert(0, str(root / "texlive" / tex_bin))
    for tool in ("pdflatex", "latexmk", "kpsewhich", "pdftoppm", "pdfinfo", "gs", "fc-list"):
        exe = shutil.which(tool, path=os.pathsep.join(dirs))
        if not exe:
            raise ValueError(f"Missing rendering tool {tool}. See evaluation/vinci/NATIVE_SETUP.md.")
        fingerprint.update(file_digest(Path(exe)).encode())
    for path in (Path("/etc/os-release"), Path("/var/lib/dpkg/status"), root / "texlive/tlpkg/texlive.tlpdb"):
        if path.is_file():
            fingerprint.update(file_digest(path).encode())
    return ("native", spec, fingerprint.hexdigest())
