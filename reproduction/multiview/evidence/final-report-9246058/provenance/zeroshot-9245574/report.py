#!/usr/bin/env python3
"""Assemble completed OSCAR fusion and benchmark results into a small report."""
import argparse
import json
import os
from pathlib import Path
import shutil


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    if not str(args.work.resolve()).startswith('/oscar/'):
        raise RuntimeError('Generate results on OSCAR.')
    root = args.work / 'multiview'
    args.output.mkdir(parents=True, exist_ok=True)
    lines = ['# Multi-camera fusion results', '',
             'All downloads, preprocessing, feature extraction, fitting and evaluation ran on OSCAR.',
             'Encoders were frozen; only eleven shared camera logits were fitted. Test identities',
             '075–124 were excluded from fitting and validation. No result is synthetic.', '']
    combined = {}
    for mode, name in [('zeroshot', 'FoundationGait 0.03B'), ('zeroshot013', 'FoundationGait 0.13B')]:
        runs = sorted((root / 'runs').glob(f'{mode}-*'))
        runs = [run for run in runs if (run / 'COMPLETE').exists()]
        if not runs:
            raise ValueError(f'No completed fusion run for {mode}.')
        run = runs[-1]
        result = json.loads((run / 'results.json').read_text())
        combined[mode] = result
        dest = args.output / run.name
        if dest.exists():
            raise ValueError(f'Report destination already exists: {dest}')
        shutil.copytree(run, dest)
        lines += [f'## {name}', '',
                  '| Probe cameras | Method | NM Rank-1 | BG Rank-1 | CL Rank-1 |',
                  '| --- | --- | ---: | ---: | ---: |']
        labels = {'single_matched': 'Matched single views', 'mean': 'Equal embedding average',
                  'distance_mean': 'Equal distance average', 'learned_seed_average': 'Learned weights (mean of 3 seeds)'}
        upstream = result['settings']['cache_manifest']['upstream_test_metrics']
        upstream_scores = [upstream[f'scalar/test_accuracy/{condition}@R1'] for condition in ['NM', 'BG', 'CL']]
        lines.append('| 1 | Original upstream evaluator | ' + ' | '.join(f'{v:.2f}%' for v in upstream_scores) + ' |')
        for k, row in result['by_k'].items():
            methods = ['single_matched'] if k == '1' else list(labels)
            for method in methods:
                scores = row['rank1_percent'][method]
                lines.append(f'| {k} | {labels[method]} | ' + ' | '.join(f'{v:.2f}%' for v in scores) + ' |')
        lines += ['', 'Matched single-view rows are recalculated on each camera group’s eligible walks.',
                  'They are means of individual-camera accuracies, not an ensemble. The learned row',
                  'averages the accuracies of three independently fitted heads, not their predictions.', '',
                  '| Cameras | Learned gain vs matched single (NM / BG / CL), pp | Gain vs equal embedding average, pp |',
                  '| --- | --- | --- |']
        for k in ['2', '3']:
            row = result['by_k'][k]
            learned = row['rank1_percent']['learned_seed_average']
            baseline = row['rank1_percent']['single_matched']
            mean = row['rank1_percent']['mean']
            delta = ' / '.join(f'{a-b:+.2f}' for a, b in zip(learned, baseline))
            extra = ' / '.join(f'{a-b:+.2f}' for a, b in zip(learned, mean))
            lines.append(f'| {k} | {delta} | {extra} |')
        lines += ['', '| Cameras | Condition | Learned gain vs single, 95% interval (pp) | Learned gain vs equal mean, 95% interval (pp) |',
                  '| --- | --- | --- | --- |']
        for k in ['2', '3']:
            uncertainty = result['by_k'][k]['uncertainty']['learned_seed_average']
            for i, condition in enumerate(['NM', 'BG', 'CL']):
                first = uncertainty['delta_vs_single_matched_ci95_pp'][i]
                second = uncertainty['delta_vs_mean_ci95_pp'][i]
                lines.append(f'| {k} | {condition} | [{first[0]:+.2f}, {first[1]:+.2f}] | [{second[0]:+.2f}, {second[1]:+.2f}] |')
        lines += ['', 'Intervals resample probe subjects while keeping the gallery fixed.',
                  'Camera configurations and both takes stay within each subject cluster.', '',
                  '| Seed | Steps run | Selected step | Validation mean Rank-1 |',
                  '| --- | ---: | ---: | ---: |']
        for seed in [1, 2, 3]:
            head = json.loads((run / f'head-seed-{seed}.json').read_text())
            lines.append(f'| {seed} | {head["steps_run"]} | {head["selected_step"]} | {head["selected_validation_mean_rank1"]:.2f}% |')
        lines += ['', f'Fusion fitting/evaluation runtime: {result["elapsed_seconds"] / 60:.1f} minutes.', '']
    lines += ['## Standard Gait3D checkpoint evaluations', '',
              '| Setting | Published R1 / R5 | Measured R1 / R5 | Measured mAP / mINP |',
              '| --- | --- | --- | --- |']
    for mode, label, target in [('zeroshot', 'Pretrained 0.03B', '41.1 / 59.0'),
                                ('zeroshot013', 'Pretrained 0.13B', '48.0 / 66.5'),
                                ('finetuned', 'Gait3D fine-tuned 0.03B', '77.7 / 89.6')]:
        candidates = sorted((args.work / 'runs').glob(f'Gait3D-{mode}-*/result.json'))
        if not candidates:
            raise ValueError(f'No completed real Gait3D result for {mode}.')
        path = candidates[-1]
        value = json.loads(path.read_text())
        combined['Gait3D-' + mode] = value
        target_dir = args.output / path.parent.name
        target_dir.mkdir(exist_ok=True)
        for filename in ['result.json', 'dataset.json', 'data-source.json', 'config.yaml', 'runtime.txt', 'gpu.txt', 'packages.txt', 'checkpoints.json', 'evaluation.log']:
            source = path.parent / filename
            if source.exists():
                shutil.copy2(source, target_dir / filename)
        observed = value.get('observed', {})
        # Keep the source schema in combined-results.json; fail rather than silently invent scores.
        if not {'Rank-1', 'Rank-5'} <= set(observed):
            raise ValueError(f'Unexpected benchmark result schema: {value.keys()}')
        metrics = observed
        import re
        log = (path.parent / 'evaluation.log').read_text(errors='replace')
        for metric in ['mAP', 'mINP']:
            matches = re.findall(r"['\"]scalar/test_accuracy/" + metric + r"['\"]:\s*([\d.eE+-]+)", log)
            if matches:
                metrics[metric] = float(matches[-1])
        def display(key):
            return f'{metrics[key]:.2f}' if key in metrics else '—'
        lines.append(f'| {label} | {target} | {display("Rank-1")} / {display("Rank-5")} | {display("mAP")} / {display("mINP")} |')
    lines += ['', 'Gait3D uses its official fixed single-probe/tracklet-gallery protocol.',
              'No synchronized Gait3D fusion was attempted: common-clock camera groups were not established.', '',
              '## Limits', '',
              '- More cameras supply more observations. This run does not isolate angular diversity from total frame count.',
              '- Only global camera weights were learned; the encoder was not fine-tuned for fused inputs.',
              '- Full-sequence, raw-feature fusion only; normalization and concatenation were not evaluated.',
              '- CASIA-B uses the previously accepted audited mirror, with its recorded missing sequences.',
              '- These results do not establish a new state of the art under an unchanged single-view input budget.', '']
    (args.output / 'RESULTS.md').write_text('\n'.join(lines))
    (args.output / 'combined-results.json').write_text(json.dumps(combined, indent=2) + '\n')
    for name in ['CASIA-B-training-data.json', 'Gait3D-test-validation.json']:
        shutil.copy2(root / 'manifests' / name, args.output / name)
    shutil.copy2(args.work / 'Gait3D-source.json', args.output / 'Gait3D-source.json')
    print(args.output / 'RESULTS.md')


if __name__ == '__main__':
    main()
