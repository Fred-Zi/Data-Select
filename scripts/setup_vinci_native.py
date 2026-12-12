#!/usr/bin/env python3
"""Install VinciCoder's offline CPU scoring environment on Linux."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request

REPO = Path(__file__).resolve().parents[1]
RECIPE = REPO / 'evaluation/vinci/score_runtime'
RECIPE_FILES = ('assets.json', 'requirements.txt', 'web-indent.patch', 'web_screenshot.py')
VISUAL = 'Design2Code/Design2Code/metrics/visual_score.py'
SCREENSHOT = 'Design2Code/Design2Code/metrics/screenshot_single.py'
TEX_STYLES = ('amsmath', 'amssymb', 'amsfonts', 'graphicx', 'xcolor', 'algorithm', 'algorithmicx',
              'algpseudocode', 'listings', 'stfloats', 'epstopdf', 'pgfplots', 'tikz', 'tikz-cd',
              'tikz-qtree', 'tikz-dependency', 'tikz-3dplot', 'tikz-network', 'threeparttable', 'adjustbox')
SYSTEM_PATH = '/usr/bin:/bin'
DOC = 'evaluation/vinci/NATIVE_SETUP.md'


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def run(args, **kwargs):
    return subprocess.run(args, check=True, **kwargs)


def preflight(root):
    if platform.system() != 'Linux' or platform.machine() != 'x86_64':
        raise ValueError('The tested native setup requires x86-64 Linux.')
    tex_bin = None
    tex_root = root / 'texlive'
    if tex_root.exists():
        options = sorted(tex_root.glob('bin/*/kpsewhich'))
        if len(options) != 1:
            raise ValueError(f'Expected one TeX Live platform under {tex_root}/bin.')
        tex_bin = options[0].parent
    paths = f'{tex_bin}:{SYSTEM_PATH}' if tex_bin else SYSTEM_PATH
    tools = ('patch', 'prlimit', 'pdflatex', 'kpsewhich', 'latexmk', 'pdftoppm', 'pdfinfo', 'gs', 'fc-list')
    missing = [tool for tool in tools if not shutil.which(tool, path=paths)]
    bwrap = shutil.which('bwrap') or shutil.which('bwrap', path=str(root / 'bin'))
    if not bwrap:
        missing.append('bwrap')
    if missing:
        raise ValueError(f'Missing Linux tools: {", ".join(missing)}.')
    env = {'PATH': paths, 'HOME': '/nonexistent', 'LANG': 'C'}
    run([bwrap, '--unshare-all', '--unshare-net', '--die-with-parent', '--new-session', '--cap-drop', 'ALL',
         '--ro-bind', '/usr', '/usr', '--ro-bind', '/lib', '/lib', '--ro-bind-try', '/lib64', '/lib64',
         '--', '/usr/bin/true'], env=env)
    # Compiling the benchmark preamble also catches missing transitive .sty files.
    with tempfile.TemporaryDirectory() as td:
        probe = Path(td) / 'probe.tex'
        preamble = '\n'.join(r'\usepackage{' + sty + '}' for sty in TEX_STYLES)
        probe.write_text(r'\documentclass{article}' + '\n' + preamble + '\n'
                         + r'\begin{document}\tikz\draw(0,0)--(1,1);\end{document}')
        result = subprocess.run(['pdflatex', '-no-shell-escape', '-interaction=nonstopmode',
                                 '-halt-on-error', 'probe.tex'], cwd=td, env=env,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors='replace')
        if result.returncode or not probe.with_suffix('.pdf').is_file():
            issue = re.search(r'(?:LaTeX Error:|^!)\s*(.+)', result.stdout, re.MULTILINE)
            detail = (issue[1] if issue else result.stdout[-1000:]).rstrip('.\n')
            raise ValueError(f'Plot TeX preamble failed to compile: {detail}.')
    # Check system libraries used by Cairo, RDKit Draw, and the pinned Chromium headless shell.
    ldconfig = shutil.which('ldconfig', path='/sbin:/usr/sbin')
    if ldconfig:
        linked = {line.split()[0] for line in subprocess.check_output(
            [ldconfig, '-p'], text=True, env=env).splitlines() if '=>' in line}
        required = ('libasound.so.2', 'libatk-1.0.so.0', 'libatk-bridge-2.0.so.0', 'libatspi.so.0',
                    'libcairo.so.2', 'libcups.so.2', 'libdbus-1.so.3', 'libdrm.so.2', 'libgbm.so.1',
                    'libglib-2.0.so.0', 'libnspr4.so', 'libnss3.so', 'libpango-1.0.so.0', 'libX11.so.6',
                    'libxcb.so.1', 'libXcomposite.so.1', 'libXdamage.so.1', 'libXfixes.so.3',
                    'libxkbcommon.so.0', 'libXrandr.so.2', 'libXrender.so.1')
        missing = [lib for lib in required if lib not in linked]
        if missing:
            raise ValueError(f'Missing system libraries: {", ".join(missing)}.')
    return str(tex_bin.relative_to(root)) if tex_bin else None


def setup_python(root, requested, env):
    prefix = root / 'venv'
    python = prefix / 'bin/python'
    def python_version(exe):
        return subprocess.check_output([exe, '-c', 'import platform;print(platform.python_version())'],
                                       text=True, env=env).strip()

    if not python.is_file():
        exe = requested or shutil.which('python3.11')
        if not exe and sys.version_info[:2] == (3, 11):
            exe = sys.executable
        if exe:
            if not python_version(exe).startswith('3.11.'):
                raise ValueError('--python must refer to Python 3.11 with venv support.')
            run([exe, '-m', 'venv', prefix], env=env)
        else:
            conda = os.environ.get('CONDA_EXE') or shutil.which('conda')
            if not conda:
                raise ValueError('Install Python 3.11 or Conda, or pass --python /path/to/python3.11.')
            run([conda, 'create', '-y', '--override-channels', '-c', 'conda-forge',
                 '-p', prefix, 'python=3.11', 'pip'], env=env)
    version = python_version(python)
    if not version.startswith('3.11.'):
        raise ValueError(f'{prefix} contains Python {version}; use a new --prefix.')
    run([python, '-m', 'pip', 'install', '--index-url', 'https://download.pytorch.org/whl/cpu',
         'torch==2.6.0+cpu', 'torchvision==0.21.0+cpu'], env=env)
    run([python, '-m', 'pip', 'install', '-r', RECIPE / 'requirements.txt'], env=env)
    run([python, '-m', 'pip', 'check'], env=env)
    run([python, '-m', 'playwright', 'install', '--only-shell', 'chromium'], env=env)
    # Launch once before the multi-GB asset download so missing browser libraries surface here.
    run([python, '-c', 'from playwright.sync_api import sync_playwright\n'
         'with sync_playwright() as pw:\n b=pw.chromium.launch();print("Chromium", b.version);b.close()'], env=env)
    info = json.loads(subprocess.check_output([python, '-m', 'pip', 'list', '--format=json'], env=env))
    return version, {p['name']: p['version'] for p in info}


def fetch(dest, cached, url, expected):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and not dest.is_symlink() and digest(dest) == expected:
        return
    if cached and (not cached.is_file() or digest(cached) != expected):
        cached = None
    print(f'{"Copying" if cached else "Downloading"} {dest.name}', flush=True)
    for attempt in range(3):
        with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as out:
            tmp = Path(out.name)
        try:
            with (cached.open('rb') if cached else urllib.request.urlopen(url, timeout=180)) as inp, tmp.open('wb') as out:
                shutil.copyfileobj(inp, out, 1024 * 1024)
            if digest(tmp) != expected:
                raise ValueError(f'SHA-256 mismatch for {dest.name}')
            tmp.replace(dest)
            return
        except (OSError, ValueError):
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)
        finally:
            tmp.unlink(missing_ok=True)


def setup_assets(root, cache):
    assets = root / 'assets'
    manifest = json.loads((RECIPE / 'assets.json').read_bytes())

    def install(item):
        name, (url, expected) = item
        target = assets / name
        original = root / '.pristine-visual_score.py' if name == VISUAL else target
        fetch(original, cache / name if cache else None, url, expected)
        if name == VISUAL:
            target.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=target.parent) as td:
                patched = Path(td) / 'patched.py'
                run(['/usr/bin/patch', '--batch', '--fuzz=0', '-o', patched, original, RECIPE / 'web-indent.patch'])
                final_hash = digest(patched)
                patched.replace(target)
            return name, final_hash
        return name, expected

    with ThreadPoolExecutor(max_workers=4) as pool:
        fingerprints = dict(pool.map(install, manifest.items()))
    screenshot = assets / SCREENSHOT
    shutil.copyfile(RECIPE / 'web_screenshot.py', screenshot)
    fingerprints[SCREENSHOT] = digest(screenshot)
    return fingerprints


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prefix', type=Path, default=os.environ.get('VINCI_NATIVE_ROOT', REPO / 'work/vinci-eval/native'))
    parser.add_argument('--python', help='Python 3.11 for the dedicated scoring venv; fallback: conda create.')
    parser.add_argument('--asset-cache', type=Path, help='Read-only local source for files listed in assets.json.')
    parser.add_argument('--check-system', action='store_true', help='Check host tools and kernel before downloading.')
    parser.add_argument('--if-missing', action='store_true', help='Reuse a matching setup completed by another job.')
    args = parser.parse_args()
    root = args.prefix.expanduser().resolve()
    tex_bin = preflight(root)
    print('Native scoring system dependencies verified.', flush=True)
    if args.check_system:
        return
    root.mkdir(parents=True, exist_ok=True)
    # Serialize installers separately so a second automatic caller can reuse a completed
    # install immediately, even while the first scoring job holds its shared runtime lock.
    with (root / '.install.lock').open('a') as serial, (root / '.setup.lock').open('a') as lock:
        fcntl.flock(serial, fcntl.LOCK_EX)
        marker = root / 'native-runtime.json'
        recipes = {name: digest(RECIPE / name) for name in RECIPE_FILES}
        def reusable():
            if args.if_missing and marker.is_file():
                saved = json.loads(marker.read_bytes())
                if saved.get('schema') == 1 and saved.get('recipe_sha256') == recipes:
                    print(f'Reusing native scoring environment at {root}.', flush=True)
                    return True
            return False

        if reusable():
            return
        fcntl.flock(lock, fcntl.LOCK_EX)
        if reusable():
            return
        owner = root / '.vinci-native-setup-v1'
        if not owner.exists():
            if any(p.name not in {'.setup.lock', '.install.lock', 'bin', 'texlive'} for p in root.iterdir()):
                raise ValueError(f'{root} is not an empty Vinci setup prefix. Choose a dedicated directory.')
            owner.touch()
        # An interrupted repair must be finished before this environment can be used.
        marker.unlink(missing_ok=True)
        env = os.environ.copy()
        for key in ('VINCI_JUDGE_API_KEY', 'POIXE_API_KEY', 'OPENAI_API_KEY', 'PYTHONPATH', 'PYTHONHOME',
                    'PIP_TARGET', 'PIP_PREFIX', 'PIP_USER'):
            env.pop(key, None)
        env.update(PYTHONNOUSERSITE='1', PIP_DISABLE_PIP_VERSION_CHECK='1', PLAYWRIGHT_BROWSERS_PATH=str(root/'browsers'))
        version, packages = setup_python(root, args.python, env)
        asset_hashes = setup_assets(root, args.asset_cache.expanduser() if args.asset_cache else None)
        browsers = sorted(p.name for p in (root/'browsers').glob('chromium_headless_shell-*') if p.is_dir())
        state = dict(schema=1, recipe_sha256=recipes,
                     asset_sha256=asset_hashes, python=version, packages=packages, browser=browsers, tex_bin=tex_bin)
        with tempfile.NamedTemporaryFile('w', dir=root, delete=False) as f:
            json.dump(state, f, sort_keys=True, indent=2)
            f.write('\n')
            f.flush()
            os.fsync(f.fileno())
            tmp = Path(f.name)
        tmp.replace(marker)
    print(f'Native scoring environment is ready at {root}.', flush=True)


if __name__ == '__main__':
    try:
        main()
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        raise SystemExit(f'Setup failed: {exc}\nSee {DOC}.') from None
