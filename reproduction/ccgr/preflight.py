"""Run bounded source/access checks and checkpoint verification on OSCAR."""
import argparse
import base64
import hashlib
import json
import os
from pathlib import Path
import sys
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
REVISION = '65e7cff26648c1faaebb31b5e4a75bac0f2c9103'
SHARE = 'https://1drv.ms/f/c/8464f220191191b1/Eov74XWuOi1Op_fdXDRzoAMBbJLrqSN1HoM4_WLNLUNm0Q?e=A8RQAJ'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('Run in a Slurm allocation.')
    args.output.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(ROOT / 'reproduction/foundationgait'))
    from prepare import CHECKPOINTS, checkpoint_path, verify
    import torch
    report = {'job_id': os.environ['SLURM_JOB_ID'], 'host': os.uname().nodename,
              'torch_version': torch.__version__, 'official_source_revision': REVISION,
              'checkpoints': {}, 'sources': {}, 'access': {},
              'dataset_downloaded': False, 'recognition_experiment_started': False}
    for mode in ('zeroshot', 'zeroshot013'):
        path = checkpoint_path(args.work / 'checkpoints', mode)
        verify(path, CHECKPOINTS[mode])
        report['checkpoints'][mode] = {'path': str(path), 'verified': True,
                                       'sha256': CHECKPOINTS[mode]['sha256']}
    for name in ('README.md', 'datasets/CCGR/CCGR.json', 'CCGR_EVA.py',
                 'configs/gaitbase/gaitbase_CCGR.yaml'):
        url = f'https://raw.githubusercontent.com/ShinanZou/CCGR/{REVISION}/{name}'
        with urllib.request.urlopen(url, timeout=30) as response:
            body = response.read(1_000_000)
        target = args.output / 'official-source' / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(body)
        report['sources'][name] = {'url': url, 'sha256': hashlib.sha256(body).hexdigest(),
                                  'bytes': len(body)}
    official = json.loads((args.output / 'official-source/datasets/CCGR/CCGR.json').read_text())
    local = json.loads((ROOT / 'datasets/CCGR/CCGR.json').read_text())
    report['official_partition_matches_local'] = official == local
    report['official_partition_counts'] = {key: len(value) for key, value in official.items()}
    share_id = 'u!' + base64.urlsafe_b64encode(SHARE.encode()).decode().rstrip('=')
    for name, url in {
        'onedrive_listing': 'https://api.onedrive.com/v1.0/shares/' + share_id + '/root/children',
        'baidu_page': 'https://pan.baidu.com/s/1GUTdGRLHyqSHw0Fcc7iUEQ?pwd=ngcw',
    }.items():
        try:
            with urllib.request.urlopen(url, timeout=30) as response:
                body = response.read(1_000_000)
                report['access'][name] = {'http_status': response.status, 'bytes': len(body)}
                # Public listings only; never record authentication cookies/tokens.
                if name == 'onedrive_listing':
                    payload = json.loads(body)
                    report['access'][name]['files'] = [
                        {'name': x.get('name'), 'bytes': x.get('size'), 'folder': 'folder' in x}
                        for x in payload.get('value', [])]
        except urllib.error.HTTPError as error:
            report['access'][name] = {'http_status': error.code}
        except Exception as error:
            report['access'][name] = {'error_type': type(error).__name__}
    report['status'] = 'preflight_complete_dataset_access_unresolved'
    (args.output / 'preflight.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
