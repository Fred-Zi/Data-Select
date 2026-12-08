"""Pin original Vinci source-partition counts and LFS IDs at the approved revision."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from huggingface_hub import HfApi,HfFileSystem
import pyarrow.parquet as pq
from runtime import atomic_json

ROOT=Path('/storage/zjs');REV='974a038fb6f695e7a935112d4df430926fc468b3';REPO='DocTron-Hub/VinciCoder-1.6M-SFT'


def main():
    original=json.loads((ROOT/'data/VinciCoder-1.6M-SFT/train/dataset_info.json').read_text())
    names=[url.rsplit('/',1)[1] for url in original['download_checksums']]
    meta=HfApi().dataset_info(REPO,revision=REV,files_metadata=True)
    blobs={s.rfilename:s for s in meta.siblings if s.rfilename in names}
    def inspect(name):
        with HfFileSystem().open(f'datasets/{REPO}@{REV}/{name}','rb',cache_type='none') as f:
            m=pq.ParquetFile(f).metadata
        b=blobs[name]
        return dict(file=name,rows=m.num_rows,row_groups=m.num_row_groups,bytes=b.size,lfs_sha256=b.lfs.sha256)
    with ThreadPoolExecutor(max_workers=3) as pool:entries=list(pool.map(inspect,names))
    offset=0
    for entry in entries:
        entry.update(global_start=offset,global_stop=offset+entry['rows']);offset+=entry['rows']
    assert offset==original['splits']['train']['num_examples']==1507981
    atomic_json(ROOT/'data/manifests/vinci/source_partitions.json',dict(
        revision=REV,repo=REPO,total_rows=offset,partitions=entries,
        source_order='saved dataset download_checksums order; repair prefix and adjacent rows independently verified',
        note='Partition origin is task provenance, not an original project/URL lineage identifier'))
    print('pinned_source_partitions',len(entries),offset,flush=True)


if __name__=='__main__':main()
