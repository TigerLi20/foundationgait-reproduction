#!/usr/bin/env python3
"""Assemble completed OSCAR fusion and benchmark results into a small report."""
import argparse
import json
import os
from pathlib import Path
import shutil


def plot_fusion(combined, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 3, figsize=(11, 6), sharex=True, sharey=True)
    styles = [('mean', 'Equal embedding average', '#2878b5', 'o'),
              ('distance_mean', 'Equal distance average', '#2b8c56', 's'),
              ('learned_seed_average', 'Learned weights, mean of 3 seeds', '#bd5734', '^')]
    low, high = 0.0, 0.0
    for row, (mode, name) in enumerate([('zeroshot', '0.03B'), ('zeroshot013', '0.13B')]):
        result = combined[mode]
        for column, condition in enumerate(['NM', 'BG', 'CL']):
            ax = axes[row, column]
            for method, label, color, marker in styles:
                values = [result['by_k'][str(k)]['rank1_percent'][method][column] - result['by_k'][str(k)]['rank1_percent']['single_matched'][column] for k in [1, 2, 3]]
                low, high = min(low, *values), max(high, *values)
                ax.plot([1, 2, 3], values, label=label, color=color, marker=marker, linewidth=1.8)
            ax.axhline(0, color='#888888', linewidth=0.7)
            ax.set_title(f'FoundationGait {name} · {condition}')
            ax.grid(axis='y', alpha=0.25)
            ax.set_xticks([1, 2, 3])
            if row == 1:
                ax.set_xlabel('Probe cameras per walking take')
    axes[0, 0].set_ylim(low - 0.7, high + 1.5)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=3, frameon=False)
    fig.suptitle('Fusion gain over single views of the same eligible walks', fontsize=13)
    fig.supylabel('Rank-1 gain (percentage points)', x=0.012)
    fig.tight_layout(rect=[0.025, 0.07, 1, 0.95])
    fig.savefig(output / 'fusion-gains.png', dpi=180)
    fig.savefig(output / 'fusion-gains.svg')
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--plot-only', action='store_true', help='Redraw an existing completed report on OSCAR.')
    args = p.parse_args()
    if not str(args.work.resolve()).startswith('/oscar/'):
        raise RuntimeError('Generate results on OSCAR.')
    if args.plot_only:
        plot_fusion(json.loads((args.output / 'combined-results.json').read_text()), args.output)
        return
    root = args.work / 'multiview'
    args.output.mkdir(parents=True, exist_ok=True)
    lines = ['# Multi-camera fusion results', '',
             'All downloads, preprocessing, feature extraction, fitting and evaluation ran on OSCAR.',
             'Encoders were frozen; only eleven shared camera logits were fitted. Test identities',
             '075–124 were excluded from fitting and validation. No result is synthetic.', '',
             'Camera weights were fitted on subjects 001–060, with 061–074 used only for',
             'validation and 075–124 used for testing (60 / 14 / 50 subjects). The original',
             'FoundationGait inference path, including horizontal body-part pooling, was kept;',
             'its strip-based backbone pretraining procedure was not rerun.', '',
             'Each fused probe combines cameras from one subject, condition and walking take.',
             'The gallery retains separate NM-01–04 sequences at one angle; probes are',
             'NM-05/06, BG-01/02 and CL-01/02. Every contributing probe camera differs from',
             'the gallery angle. All 495 two-camera and 1,320 three-camera configurations',
             'were evaluated. The single-view comparisons use the same eligible walks.', '']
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
        # Human-readable camera-by-camera tables accompany the compact subject counts.
        import csv
        import gzip
        import numpy as np
        for k in ['1', '2', '3']:
            directory = dest / f'k{k}'
            camera_sets = json.loads((directory / 'camera-configurations.json').read_text())
            with np.load(directory / 'subject-prediction-counts.npz') as counts:
                denominators = counts['denominator'].sum(1)
                successes = {method: counts['numerator_' + method].sum(1) for method in ['single_matched', 'mean', 'distance_mean', 'learned_seed_average']}
            with gzip.open(directory / 'camera-metrics.csv.gz', 'wt', newline='') as stream:
                writer = csv.writer(stream)
                writer.writerow(['gallery_angle', 'probe_angles', 'condition', 'eligible_query_takes', 'method', 'rank1_percent'])
                for i, cameras in enumerate(camera_sets):
                    for c, condition in enumerate(['NM', 'BG', 'CL']):
                        for method, numerator in successes.items():
                            writer.writerow([cameras['gallery'], '+'.join(cameras['probes']), condition,
                                             int(denominators[i, c]), method, f'{100 * numerator[i, c] / denominators[i, c]:.8f}'])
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
    gaitbase_results = {}
    for dataset in ['CASIA-B', 'Gait3D']:
        candidates = sorted((root / 'benchmarks').glob(f'GaitBase-{dataset}-*/result.json'))
        candidates = [path for path in candidates if (path.parent / 'COMPLETE').exists()]
        if not candidates:
            raise ValueError(f'No completed GaitBase reference for {dataset}.')
        path = candidates[-1]
        value = json.loads(path.read_text())
        combined['GaitBase-' + dataset] = value
        gaitbase_results[dataset] = value
        shutil.copytree(path.parent, args.output / path.parent.name)
    metrics = gaitbase_results['Gait3D']['observed']
    lines.append(f'| GaitBase (dataset-supervised) | 64.6 / — | {metrics["Rank-1"]:.2f} / {metrics["Rank-5"]:.2f} | {metrics["mAP"]:.2f} / {metrics["mINP"]:.2f} |')
    metrics = gaitbase_results['CASIA-B']['observed']
    differences = gaitbase_results['CASIA-B']['difference_percentage_points']
    lines += ['', '## Additional OpenGait CASIA-B reference', '',
              '| Released supervised model | Published NM / BG / CL | Measured NM / BG / CL |',
              '| --- | --- | --- |',
              '| GaitBase | 97.6 / 94.0 / 77.4 | ' + ' / '.join(f'{metrics[key]:.2f}' for key in ['NM@R1', 'BG@R1', 'CL@R1']) + ' |', '',
              'The CASIA-B GaitBase differences are ' + ' / '.join(f'{differences[key]:+.2f}' for key in ['NM@R1', 'BG@R1', 'CL@R1']) + ' percentage points;',
              'their cause was not isolated. These measured values were preserved.', '',
              'GaitBase uses dataset-supervised training, unlike the frozen zero-shot FoundationGait',
              'encoders used for fusion. This is a reference benchmark, not a controlled estimate',
              'of fusion gain. A fused multi-camera query also has more observations than a',
              'single-view published benchmark.']
    lines += ['', 'Gait3D uses its official fixed single-probe/tracklet-gallery protocol.',
              'No synchronized Gait3D fusion was attempted: common-clock camera groups were not established.', '',
              '## Limits', '',
              '- More cameras supply more observations. This run does not isolate angular diversity from total frame count.',
              '- Only global camera weights were learned; the encoder was not fine-tuned for fused inputs.',
              '- The learned fusion system uses CASIA-B training labels; only its frozen encoder is zero-shot. Equal averaging uses no new training labels.',
              '- Full-sequence, raw-feature fusion only; normalization and concatenation were not evaluated.',
              '- CASIA-B uses the previously accepted audited mirror, with its recorded missing sequences.',
              '- These results do not establish a new state of the art under an unchanged single-view input budget.', '']
    lines += ['Published reference sources: [FoundationGait](https://arxiv.org/html/2512.00691v3),',
              '[OpenGait model zoo](https://github.com/ShiqiYu/OpenGait/blob/master/docs/1.model_zoo.md).',
              'Released checkpoint revisions and SHA256 hashes are recorded in the JSON evidence.', '']
    plot_fusion(combined, args.output)
    lines += ['![Fusion gain over matched single views](fusion-gains.png)', '']
    (args.output / 'RESULTS.md').write_text('\n'.join(lines))
    (args.output / 'combined-results.json').write_text(json.dumps(combined, indent=2) + '\n')
    for name in ['CASIA-B-training-data.json', 'Gait3D-test-validation.json']:
        shutil.copy2(root / 'manifests' / name, args.output / name)
    shutil.copy2(args.work / 'Gait3D-source.json', args.output / 'Gait3D-source.json')
    print(args.output / 'RESULTS.md')


if __name__ == '__main__':
    main()
