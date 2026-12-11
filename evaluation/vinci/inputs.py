"""Rebuild the six Vinci benchmark splits from pinned public datasets."""
import argparse
from collections import defaultdict
import fcntl
import hashlib
import json
from pathlib import Path
import tarfile
import tempfile
import time
import zipfile

HERE = Path(__file__).resolve().parent
SPLITS = ('chart600', 'chart1800', 'svg', 'web', 'plot', 'chem')
# Each lock covers IDs, exact image bytes, prompt and reference; the second digest covers order.
LOCK = {
    'chart600': (600, '61d89431a283bbdd677193a2314ad7508d7731005d0a46a74a9762d7fd295474', '924201b602adff538b512fc31fd9618ca9618a80bde3ac0954ce8c6f7aa7ffc2'),
    'chart1800': (1800, 'cf90672a9c71598d6b4eccb0881cf107d26f61a557358389a88714818bf1d173', '3633db411c1330a98d360fb80b84997d4e564b5f5ad2c3570d603917808f5399'),
    'svg': (1000, 'bf7ab62d810a25c158aa60572f41d9cf6a8ecaff4f33f7543a91716ea15d6c39', '49134d83f2aecce23421ef372899597e06f9702ed3c217ab6d4789583df8b0dd'),
    'web': (484, '7523cfabfdd91f4971f7ffeeb98a25a42e1632728643c81be96a6b3bb456fbb8', 'c0d3034fc6bd3bbb1469d5ffb346280315ec06b288098b48f30a8ac74dd28d45'),
    'plot': (100, '6cf3bc3dde95f8d3034334a128610f54bbf77d9367ebe76c4ed049766930a017', '5ccf91d6e5e3fa8e3b52368d9291c5b820055a5a95d517d5edf4f5b63e52dc69'),
    'chem': (128, '5e712b445946610318bb6e053931610c02116318fc01fd0338a983e27dd3b718', '04ff085ec87ea08a7487a391902149e13445719af1f06de23468f77a8eae1080'),
}
RICK_SHA = '8270b7afe0b58a925f4482dd51510c59023c7642815f4f121c39225a9166d2fa'
# Public archives stay in the user's cache and are independent of the Git checkout.
HF_FILES = {
    'chart.tar.gz': ('ChartMimic/ChartMimic', '0c46ca5103b03fea520fb6e5b2d87c8a0372aaf1', 'dataset-iclr.tar.gz', 'a9b774a165e2e534f02b269285736cb2eed6bdb433d603a66e835fd768336866'),
    'svg.json': ('lili24/UniSVG', '0f702efb89f1f5d956b6cbcd6b834136f29449bd', 'test.json', 'cc3318087488b81f3c1223a8c0bc37722745925a3382b8437ae5f41e7477c4c9'),
    'svg.zip': ('lili24/UniSVG', '0f702efb89f1f5d956b6cbcd6b834136f29449bd', 'png.zip', 'baec545d09a0b624086291a646542d24bb55ec0610ac30a6987fc3eaff6a7617'),
    'plot.parquet': ('stanford-crfm/image2struct-latex-v1', 'd889f4a4bed5d6394a5966e35f37686fae4070a2', 'plot/test-00000-of-00001.parquet', '2242e57d5a67987e29068ad6ff4676d91e056e4c27c2f28f3d72b91190db0352'),
    'chem.parquet': ('allenai/CoSyn-400K', '86e46e1fd5e754d056169f0fb38f06c6997ff7de', 'chemical/validation-00000-of-00001.parquet', 'ec23dff833d718de753b37e658293986644acca93ea2e771d00100e06170c52a'),
}
PUBLIC_FILES = {
    'dims.jsonl': ('https://raw.githubusercontent.com/ChartMimic/ChartMimic/92ba5b97b908c607f630c3ffbb5043de9de62b76/dimentions_info.jsonl',
                   '440b9749e4ce042a06b78b7ca5086ab32c322bc869b4878b4b47cd0a75c6031d'),
    'web.zip': ('https://drive.usercontent.google.com/download?id=12uRO5EC7hkg6qAOyfJhb4YsrQ_qpL5bt&export=download&confirm=t',
                '32e073f05ba2ea7a62508ee3b0fb4c2da9e22450c34eb0a03775494e92863694'),
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def file_sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def compact(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(',', ':')).encode()


def check(value, expected, label):
    if value != expected:
        raise ValueError(f'{label}: expected {expected}, got {value}')


def asset(cache, name):
    """Use a local verified archive if available, else fetch the pinned artifact."""
    cache.mkdir(parents=True, exist_ok=True)
    if name in HF_FILES:
        repo, revision, filename, checksum = HF_FILES[name]
    else:
        url, checksum = PUBLIC_FILES[name]
    local = cache / name
    if local.is_file():
        check(file_sha(local), checksum, str(local))
        return local
    if name in HF_FILES:
        from huggingface_hub import hf_hub_download

        print(f'Resolving {repo}/{filename} at revision {revision} (HF cache or download)', flush=True)

        result = Path(hf_hub_download(repo, filename, revision=revision, repo_type='dataset'))
        check(file_sha(result), checksum, filename)
        return result
    import requests

    print(f'Downloading {name}...', flush=True)
    for attempt in range(3):
        try:
            with tempfile.NamedTemporaryFile(dir=cache, delete=False) as stream:
                tmp = Path(stream.name)
                try:
                    with requests.get(url, stream=True, timeout=(15, 120)) as response:
                        response.raise_for_status()
                        for block in response.iter_content(chunk_size=1 << 20):
                            stream.write(block)
                    stream.flush()
                    check(file_sha(tmp), checksum, name)
                    tmp.replace(local)
                finally:
                    tmp.unlink(missing_ok=True)
            return local
        except (requests.Timeout, requests.ConnectionError):
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)


def verify(root, split):
    count, digest, order_digest = LOCK[split]
    rows = json.loads((root / f'{split}.json').read_bytes())
    refs = json.loads((root / 'references' / f'{split}.json').read_bytes())
    check(len(rows), count, f'{split} row count')
    ids = [row['id'] for row in rows]
    check(sha(compact(ids)), order_digest, f'{split} ordered IDs')
    if set(ids) != refs.keys():
        raise ValueError(f'{split}: selected IDs and reference IDs differ')
    fingers = []
    for row in rows:
        sid = row['id']
        relative = f'images/{split}/{sid}.png'
        check(row['image'], relative, sid)
        fingers.append([sid, file_sha(root / relative), sha(row['prompt'].encode()), sha(refs[sid].encode())])
    check(sha(b''.join(compact(row) + b'\n' for row in sorted(fingers))), digest, f'{split} fingerprint')
    if split == 'web':
        check(file_sha(root / 'rick.jpg'), RICK_SHA, 'Design2Code/rick.jpg')
    print(f'{split}: verified {count} images, prompts and references', flush=True)


def chart_rows(cache, split, prompt):
    prefix = 'direct_' + split.removeprefix('chart')
    with asset(cache, 'dims.jsonl').open() as stream:
        dimensions = {r['file']: (r['width'], r['height']) for r in map(json.loads, stream)}
    samples = defaultdict(dict)
    with tarfile.open(asset(cache, 'chart.tar.gz'), 'r|gz') as archive:
        for member in archive:
            path = Path(member.name)
            if (member.isfile() and path.parent.name == prefix and not path.name.startswith('.')
                    and path.suffix in ('.png', '.py')):
                pair = samples[path.stem]
                if path.suffix in pair:
                    raise ValueError(f'Duplicate {member.name}')
                pair[path.suffix] = archive.extractfile(member).read()
    for sid, pair in sorted(samples.items()):
        width, height = dimensions[sid + '.py']
        yield sid, pair['.png'], prompt.format(width=width, height=height), pair['.py'].decode()


def svg_rows(cache):
    annotations = json.loads(asset(cache, 'svg.json').read_bytes())
    needed = {Path(r['image_path']).name for r in annotations if r['type'] == 'ISVGEN'}
    with zipfile.ZipFile(asset(cache, 'svg.zip')) as archive:
        files = {}
        for member in archive.namelist():
            name = Path(member).name
            if name in needed:
                if name in files:
                    raise ValueError(f'Duplicate UniSVG evaluation image: {name}')
                files[name] = member
        for i, row in enumerate(annotations):
            if row['type'] == 'ISVGEN':
                yield str(i), archive.read(files[Path(row['image_path']).name]), row['q_text'], row['a_text']


def web_rows(cache, root, prompt):
    with zipfile.ZipFile(asset(cache, 'web.zip')) as archive:
        (root / 'rick.jpg').write_bytes(archive.read('testset_final/rick.jpg'))
        for name in sorted(archive.namelist()):
            path = Path(name)
            if path.parent == Path('testset_final') and path.suffix == '.html':
                yield path.stem, archive.read(str(path.with_suffix('.png'))), prompt, archive.read(name).decode()


def parquet_rows(cache, split, prompt):
    import pyarrow.parquet as pq
    id_key, answer = ('num_id', 'structure') if split == 'plot' else ('id', 'code')
    for batch in pq.ParquetFile(asset(cache, split + '.parquet')).iter_batches(columns=[id_key, 'image', answer]):
        for row in batch.to_pylist():
            yield str(row[id_key]), row['image']['bytes'], prompt, row[answer]


def build(root, cache, split):
    prompts = json.loads((HERE / 'prompts.json').read_bytes())
    if split.startswith('chart'):
        examples = chart_rows(cache, split, prompts['chart'])
    elif split == 'web':
        examples = web_rows(cache, root, prompts[split])
    elif split == 'svg':
        examples = svg_rows(cache)
    else:
        examples = parquet_rows(cache, split, prompts[split])
    image_dir = root/'images'/split
    image_dir.mkdir(parents=True)
    (root/'references').mkdir()
    items, refs = [], {}
    for sid, image, prompt, ref in examples:
        if sid in refs or Path(sid).name != sid or sid in ('', '.', '..'):
            raise ValueError(f'Invalid or repeated {split} ID: {sid}')
        path = image_dir / (sid + '.png')
        path.write_bytes(image)
        refs[sid] = ref
        items.append(dict(id=sid, image=path.relative_to(root).as_posix(), prompt=prompt))
    (root/'references'/f'{split}.json').write_bytes(compact(refs) + b'\n')
    (root/f'{split}.json').write_bytes(compact(items) + b'\n')
    verify(root, split)


def prepare_inputs(dest: Path, splits, cache_dir=None, offline=False):
    """Read prepared splits offline, or stage and validate newly downloaded splits before exposing them."""
    dest = Path(dest).expanduser().resolve()
    cache = Path(cache_dir).expanduser().resolve() if cache_dir else dest/'.downloads'
    for split in splits:
        if split not in SPLITS:
            raise ValueError(f'Unknown split {split}')
        manifest = dest / (split + '.json')
        if manifest.exists() or offline:
            verify(dest, split)
            continue
        dest.mkdir(parents=True, exist_ok=True)
        with (dest/'.prepare.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if manifest.is_file():
                verify(dest, split)
                continue
            with tempfile.TemporaryDirectory(prefix=f'.{split}-', dir=dest) as td:
                stage = Path(td)
                build(stage, cache, split)
                # A manifest is the commit point; orphaned assets from an interrupted transfer can be replaced.
                (dest/'images'/split).mkdir(parents=True, exist_ok=True)
                (dest/'references').mkdir(exist_ok=True)
                for p in (stage/'images'/split).iterdir():
                    p.replace(dest/'images'/split/p.name)
                (stage/'references'/manifest.name).replace(dest/'references'/manifest.name)
                if split == 'web':
                    (stage/'rick.jpg').replace(dest/'rick.jpg')
                (stage/manifest.name).replace(manifest)
    return dest


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--splits', choices=SPLITS, nargs='+', default=SPLITS)
    parser.add_argument('--cache-dir', type=Path, help='Directory with verified public archives; HF also reuses its Hub cache.')
    parser.add_argument('--verify', action='store_true', help='Verify an already prepared dataset without downloading.')
    args = parser.parse_args()
    prepare_inputs(args.output, args.splits, args.cache_dir, offline=args.verify)
