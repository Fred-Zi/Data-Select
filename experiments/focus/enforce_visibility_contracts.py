"""Do not certify a blocked scripted canvas or unresolved image from mean RGB."""
import json
from pathlib import Path
import shutil
from runtime import atomic_json
from visibility_contract import contract

ROOT=Path('/storage/zjs/res/selection_v2/visibility/real_audit_200_v2')


def main():
    changed=[]
    for path in ROOT.glob('*/render_status.json'):
        status=json.loads(path.read_text());reference=path.with_name('reference.json')
        if status['state']!='rendered' or not reference.exists():continue
        source=json.loads(reference.read_text());check=contract(source)
        pixel=bool(status.get('pixel_alignment_verified',status.get('same_shape') and status.get('mean_rgb_error',1)<=.01))
        status.update(pixel_alignment_verified=pixel,visibility_contract_verified=check['verified'],
                      alignment_verified=bool(pixel and check['verified']))
        if not check['verified']:
            backup=path.with_name('render_status.before_contract_check.json')
            if not backup.exists():shutil.copy2(path,backup)
            status.update(focus_support='common_branch',failure_reason=check['reason'])
            focus=path.with_name('focus_status.json')
            if focus.exists():
                current=json.loads(focus.read_text())
                for key in ('focus_all','focus_mid','layers'):current.pop(key,None)
                current.update(state='attention_extracted',support=check['reason']);atomic_json(focus,current)
            changed.append(path.parent.name)
        atomic_json(path,status)
    print('unverified_contracts_kept_NA',changed,flush=True)


if __name__=='__main__':main()
