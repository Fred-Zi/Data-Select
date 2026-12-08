"""Freeze external benchmark denominators and fingerprints before comparison."""
import hashlib
import json
from pathlib import Path
from audit import image_info,normalize_code
from runtime import atomic_json


def main():
    root=Path('/storage/zjs/data/benchmarks')
    report=Path('/storage/zjs/res/selection_v2/reports/benchmark_index.json')
    all_records=[]
    for name,folder,extension,expected in [('ChartMimic',root/'ChartMimic/dataset/direct_1800','.py',1800),
                                            ('Design2Code',root/'Design2Code/testset_final','.html',484)]:
        codes=sorted(folder.glob('*'+extension))
        if len(codes)!=expected:
            raise ValueError(f'{name} expected {expected} code entries, found {len(codes)}; no silent denominator change')
        records=[]
        for codepath in codes:
            png=codepath.with_suffix('.png')
            alternatives=[p for p in [png,codepath.with_suffix('.jpg')] if p.exists()]
            code=normalize_code(codepath.read_text())
            row=dict(benchmark=name,id=codepath.stem,code_path=str(codepath),
                     code_sha256=hashlib.sha256(code.encode()).hexdigest(),image_path=None,
                     image_status='missing',state='pending_gt_eligibility_audit')
            if alternatives:
                imagepath=alternatives[0]
                row.update(image_path=str(imagepath),image=image_info(imagepath.read_bytes()),image_status='indexed')
            records.append(row)
        all_records.extend(records)
        print(name,len(records),'images',sum(r['image_path'] is not None for r in records),flush=True)
    atomic_json(report,dict(state='fixed_raw_benchmark_index',records=all_records,
         caveat='GT eligibility/render contract must be audited before final denominator freeze; no per-model intersection'))


if __name__=='__main__':main()
