"""Audit full-CCGR sequence metadata without assuming all nominal slots exist.

Run against an extracted, authorized dataset on an OSCAR compute node. This
stage only inspects paths; it never loads pickle contents. Payload validation
and same-walk provenance review remain required before recognition runs.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.partial')
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def inventory(root, partition_path, output):
    root = Path(root).resolve()
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    partition = json.loads(Path(partition_path).read_text())
    train, test = map(set, (partition['TRAIN_SET'], partition['TEST_SET']))
    if train & test:
        raise ValueError('Fitting and test identity partitions overlap.')
    seen = set()
    groups = defaultdict(set)
    subjects = set()
    conditions, views = Counter(), Counter()
    rejected, empty = [], []
    counts = Counter()
    manifest_path = output / 'sequences.jsonl.partial'
    with manifest_path.open('w') as manifest:
        for path in sorted(root.glob('*/*/*/*.pkl')):
            if not re.search(r'sil(?:[-_.]|$)', path.name, flags=re.I):
                continue
            sid, take, view, _ = path.relative_to(root).parts
            view = view.removesuffix('.avi')
            key = (sid, take, view)
            if key in seen:
                raise ValueError(f'Duplicate silhouette key: {key}')
            seen.add(key)
            if sid not in train | test:
                rejected.append(str(path.relative_to(root)))
                continue
            if path.stat().st_size == 0:
                empty.append(str(path.relative_to(root)))
                continue
            subjects.add(sid)
            groups[(sid, take)].add(view)
            conditions[take] += 1
            views[view] += 1
            counts['train' if sid in train else 'test'] += 1
            manifest.write(json.dumps({'subject': sid, 'take': take, 'view': view,
                                      'path': str(path), 'bytes': path.stat().st_size}) + '\n')
    if not seen:
        raise ValueError('No silhouette PKLs found in expected subject/take/view/file layout.')
    manifest_path.replace(output / 'sequences.jsonl')
    # Select a validation subset of official TRAIN identities only, before seeing
    # features or accuracies. Existing-but-unlisted identities remain excluded.
    ordered_train = sorted(train & subjects,
                           key=lambda sid: hashlib.sha256(('ccgr-validation-1729:' + sid).encode()).hexdigest())
    n_val = max(1, round(len(ordered_train) * 0.2))
    validation = ordered_train[:n_val]
    fitting = ordered_train[n_val:]
    actual_test = sorted(test & subjects, key=int)
    write_json(output / 'fusion-partition.json', {'FIT_SET': fitting, 'VALIDATION_SET': validation,
                                                'TEST_SET': actual_test})
    missing_gallery = sorted(sid for sid in subjects if (sid, 'NM1') not in groups)
    report = {'dataset_root': str(root), 'partition_source': str(partition_path),
              'partition_sha256': hashlib.sha256(Path(partition_path).read_bytes()).hexdigest(),
              'official_partition_counts': {'train': len(train), 'test': len(test)},
              'observed_subjects': len(subjects), 'sequence_counts': dict(counts),
              'subjects_missing_from_official_train': sorted(train - subjects, key=int),
              'subjects_missing_from_official_test': sorted(test - subjects, key=int),
              'subjects_without_NM1_gallery': missing_gallery,
              'unknown_subject_files': rejected, 'empty_files': empty,
              'condition_counts': dict(sorted(conditions.items())),
              'view_counts': dict(sorted(views.items())),
              'same_subject_take_view_count_histogram': dict(Counter(len(v) for v in groups.values())),
              'fusion_partition_counts': {'fit': len(fitting), 'validation': len(validation), 'test': len(actual_test)},
              'payloads_validated': False, 'same_walk_provenance_confirmed': False,
              'ready_for_experiment': False,
              'remaining_gates': ['Confirm same-take camera grouping from source documentation and sample data.',
                                  'Validate silhouette payload shape, dtype, frame count and quality.',
                                  'Review missing identities, NM1 galleries and camera coverage.',
                                  'Freeze camera configurations and evaluation protocol before test extraction.']}
    write_json(output / 'inventory.json', report)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--partition', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(inventory(args.root, args.partition, args.output), indent=2))
