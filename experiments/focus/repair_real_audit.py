"""Preserve the original 200 IDs and rerender into a separate versioned audit."""
import argparse
import json
from pathlib import Path
from runtime import atomic_json

ROOT=Path('/storage/zjs/res/selection_v2/visibility')


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--only',nargs='*');args=parser.parse_args()
    old=json.loads((ROOT/'real_audit_200/manifest.json').read_text())
    dest=ROOT/'real_audit_200_v2';dest.mkdir(exist_ok=True)
    examples=[]
    for original in old['examples']:
        if args.only and original['id'] not in args.only:continue
        sample=dict(original);directory=dest/sample['id'];directory.mkdir(exist_ok=True)
        sample.update(output=str(directory),original_audit_output=original['output'])
        if not sample.get('input'):
            atomic_json(directory/'render_status.json',dict(state='no_verified_input_image',
                        input_images=sample.get('input_images'),focus_support='common_branch',
                        reason='No source image is manufactured for text-only records'))
        atomic_json(directory/'sample.json',sample)
        examples.append(sample)
    atomic_json(dest/('manifest.pilot.json' if args.only else 'manifest.json'),
                dict(old,examples=examples,state='same_200_ids_pending_visibility_review',
                     original_manifest=str(ROOT/'real_audit_200/manifest.json'),review_complete=False))


if __name__=='__main__':main()
