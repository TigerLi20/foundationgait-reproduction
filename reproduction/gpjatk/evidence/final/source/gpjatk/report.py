"""Build standalone HTML, figures and CSVs from completed GPJATK experiments."""
import argparse
import base64
import csv
import gzip
import hashlib
import html
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

METHODS = ['single_matched', 'mean', 'distance_mean', 'learned_seed_average', 'adaptive_seed_average']
LABELS = ['Matched single cameras', 'Equal embeddings', 'Equal distances', 'Fixed learned weights', 'Quality adaptive weights']
COLORS = ['#667085', '#2e90fa', '#12b76a', '#f79009', '#7f56d9']
CONDITIONS = ['Normal walking', 'Changed clothes', 'Backpack']


def write_csv(path, rows):
    if not rows:
        raise ValueError('No CSV rows.')
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('Build report in an OSCAR allocation.')
    root, out = args.work / 'gpjatk', args.output
    out.mkdir(parents=True, exist_ok=True)
    reports = {}
    for mode in ['zeroshot', 'zeroshot013']:
        path = root / 'results' / mode
        if not (path / 'COMPLETE').exists():
            raise ValueError(f'Experiment incomplete: {mode}')
        reports[mode] = json.loads((path / 'results.json').read_text())
        shutil.copytree(path, out / mode, dirs_exist_ok=True)
    for name in ['source.json', 'prepared.json', 'locked-protocol.json', 'jobs.json', 'visual-qc.json']:
        if (root / name).exists():
            shutil.copyfile(root / name, out / name)
    for name in ['Readme.txt', 'ListOfSequences.txt']:
        shutil.copyfile(root / 'raw' / name, out / name)
    repo = Path(__file__).resolve().parents[2]
    shutil.copytree(repo / 'reproduction/gpjatk', out / 'source/gpjatk',
                    ignore=shutil.ignore_patterns('__pycache__', 'evidence'), dirs_exist_ok=True)
    (out / 'source/ccgr').mkdir(parents=True, exist_ok=True)
    shutil.copyfile(repo / 'reproduction/ccgr/fusion.py', out / 'source/ccgr/fusion.py')
    provenance = {'repository_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=repo, text=True).strip(),
                  'python': sys.version, 'upstream_source_sha256': {}}
    for name in ['datasets/pretreatment.py', 'opengait/modeling/models/foundationgait.py',
                 'opengait/modeling/modules.py', 'opengait/modeling/multidataset_model.py',
                 'opengait/modeling/base_model.py', 'opengait/data/transform.py',
                 'opengait/data/collate_fn.py', 'opengait/data/dataset.py',
                 'reproduction/foundationgait/prepare.py']:
        target = out / 'source/upstream' / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(repo / name, target)
        provenance['upstream_source_sha256'][name] = hashlib.sha256(target.read_bytes()).hexdigest()
    for mode in reports:
        target = out / 'source/configs' / mode
        target.mkdir(parents=True, exist_ok=True)
        for name in ['config.yaml', 'manifest.json']:
            shutil.copyfile(root / 'features' / mode / name, target / name)
    (out / 'logs').mkdir(exist_ok=True)
    for path in repo.glob('gpjatk-*.out'):
        shutil.copyfile(path, out / 'logs' / path.name)
    (out / 'source-provenance.json').write_text(json.dumps(provenance, indent=2) + '\n')
    package_versions = {name: importlib.metadata.version(name)
                        for name in ['torch', 'numpy', 'opencv-python-headless', 'matplotlib', 'py7zr']}
    (out / 'package-versions.json').write_text(json.dumps(package_versions, indent=2) + '\n')
    table_rows, camera_rows = [], []
    for mode, report in reports.items():
        for k in (1, 2, 3):
            result = report['results'][str(k)]
            for method, label in zip(METHODS, LABELS):
                if k == 1 and method != 'single_matched':
                    continue
                for condition, title in enumerate(CONDITIONS):
                    lo, hi = result['bootstrap']['methods'][method]['rank1_ci95'][condition]
                    delta_lo, delta_hi = result['bootstrap']['methods'][method]['delta_vs_single_matched_ci95_pp'][condition]
                    table_rows.append({'encoder': mode, 'cameras': k, 'method': label,
                        'condition': title, 'rank1_percent': result['rank1'][method][condition],
                        'rank5_percent': result['rank5'][method][condition],
                        'rank1_ci95_low': lo, 'rank1_ci95_high': hi,
                        'gain_vs_matched_single_pp': result['rank1'][method][condition] - result['rank1']['single_matched'][condition],
                        'gain_ci95_low': delta_lo, 'gain_ci95_high': delta_hi,
                        'eligible_subjects': result['eligible_subjects_per_condition'][condition]})
            counts = np.load(root / 'results' / mode / f'k{k}-subject-counts.npz')
            den = counts['denominator']
            configs = report['protocol']['camera_configurations'][str(k)]
            for method, label in zip(METHODS, LABELS):
                n = counts['rank1_' + method]
                for ci, config in enumerate(configs):
                    for c, title in enumerate(CONDITIONS):
                        camera_rows.append({'encoder': mode, 'cameras': k, 'method': label,
                            'condition': title, 'gallery': config['gallery'], 'probes': '+'.join(config['probes']),
                            'eligible_queries': float(den[ci, :, c].sum()),
                            'rank1_percent': float(100 * n[ci, :, c].sum() / den[ci, :, c].sum())})
    write_csv(out / 'summary.csv', table_rows)
    write_csv(out / 'camera-configurations.csv', camera_rows)

    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), sharex=True)
    for row, (mode, report) in enumerate(reports.items()):
        for c, title in enumerate(CONDITIONS):
            ax = axes[row, c]
            for m, method in enumerate(METHODS[1:]):
                values, low, high = [], [], []
                for k in (2, 3):
                    result = report['results'][str(k)]
                    value = result['rank1'][method][c] - result['rank1']['single_matched'][c]
                    lo, hi = result['bootstrap']['methods'][method]['delta_vs_single_matched_ci95_pp'][c]
                    values.append(value)
                    low.append(max(0, value - lo))
                    high.append(max(0, hi - value))
                positions = np.arange(2) + (m - 1.5) * .18
                ax.bar(positions, values, width=.17, color=COLORS[m+1],
                       yerr=[low, high], capsize=2, label=LABELS[m+1])
            ax.axhline(0, color='#344054', linewidth=.8)
            ax.set_xticks([0, 1], ['2 cameras', '3 cameras'])
            ax.set_title(f'{"0.03B" if mode == "zeroshot" else "0.13B"} · {title}')
            ax.set_ylabel('Rank-1 gain over matched singles (pp)')
            ax.grid(axis='y', alpha=.2)
            ax.set_axisbelow(True)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=4, frameon=False, bbox_to_anchor=(.5, .025))
    fig.suptitle('GPJATK: does combining camera views improve gait recognition?', fontsize=17, y=.99)
    fig.text(.5, .005, 'Four-fold held-out probes; fixed 32-person gallery. Normal: 32 people; changed clothes: 6; backpack: 7.\n95% intervals resample probe subjects with trained heads and gallery fixed.', ha='center', fontsize=9)
    fig.tight_layout(rect=[0, .1, 1, .95])
    fig.savefig(out / 'fusion-gains.png', dpi=180)
    fig.savefig(out / 'fusion-gains.svg')
    plt.close(fig)

    selected_steps = []
    for mode in reports:
        for path in (root / 'results' / mode).glob('fold-*-seed-*.json'):
            value = json.loads(path.read_text())
            selected_steps.append({'encoder': mode, 'fold': value['fold']['fold'],
                                   'method': value['method'], 'seed': value['seed'],
                                   'selected_step': value['selected_step'],
                                   'validation_score': value['selected_validation_score']})
    write_csv(out / 'selected-checkpoints.csv', selected_steps)
    decisive = {'above_zero': 0, 'includes_zero': 0, 'below_zero': 0}
    adaptive_gains = []
    for report in reports.values():
        for k in ('2', '3'):
            result = report['results'][k]
            for c in range(3):
                lo, hi = result['bootstrap']['methods']['adaptive_seed_average']['delta_vs_mean_ci95_pp'][c]
                decisive['above_zero' if lo > 0 else 'below_zero' if hi < 0 else 'includes_zero'] += 1
                adaptive_gains.append(result['rank1']['adaptive_seed_average'][c] - result['rank1']['mean'][c])
    uniform_selected = sum(s['method'] == 'adaptive' and s['selected_step'] == 0 for s in selected_steps)
    insight = (f'Quality-adaptive weighting changed Rank-1 by {min(adaptive_gains):+.2f} to {max(adaptive_gains):+.2f} percentage points '
               f'relative to equal embedding averaging across the 12 encoder/camera-count/condition comparisons. '
               f'Paired 95% intervals were above zero in {decisive["above_zero"]}, included zero in {decisive["includes_zero"]}, '
               f'and were below zero in {decisive["below_zero"]} comparisons. '
               f'Validation retained equal initial weights for {uniform_selected} of 24 adaptive fold/seed fits.')
    cards = []
    for mode, report in reports.items():
        rows = []
        for k in (1, 2, 3):
            result = report['results'][str(k)]
            for method, label in zip(METHODS, LABELS):
                if k == 1 and method != 'single_matched':
                    continue
                values = []
                for c in range(3):
                    lo, hi = result['bootstrap']['methods'][method]['rank1_ci95'][c]
                    values.append(f'<td>{result["rank1"][method][c]:.2f}% <small>[{lo:.2f}, {hi:.2f}]</small></td>')
                rows.append(f'<tr><td>{k}</td><td>{html.escape(label)}</td>{"".join(values)}</tr>')
        cards.append(f'<h2>FoundationGait {"0.03B" if mode == "zeroshot" else "0.13B"}</h2>'
            '<table><thead><tr><th>Probe cameras</th><th>Method</th><th>Normal Rank-1</th><th>Clothes Rank-1</th><th>Bag Rank-1</th></tr></thead>'
            f'<tbody>{"".join(rows)}</tbody></table>')
    image = base64.b64encode((out / 'fusion-gains.png').read_bytes()).decode()
    document = f'''<!doctype html><html lang="en"><meta charset="utf-8"><title>GPJATK multi-camera fusion results</title>
<style>body{{font:16px/1.6 system-ui,sans-serif;max-width:1200px;margin:40px auto;padding:0 24px;color:#182230;background:#fafafa}}h1,h2{{line-height:1.2}}table{{border-collapse:collapse;width:100%;font-size:14px;background:white}}td,th{{padding:10px;text-align:left;border-bottom:1px solid #ddd}}small{{display:block;color:#475467}}img{{width:100%}}.lead{{font-size:19px}}li{{margin-bottom:8px}}</style>
<h1>GPJATK multi-camera gait fusion</h1><p class="lead">{html.escape(insight)}</p>
<img alt="Fusion gains and subject-cluster confidence intervals" src="data:image/png;base64,{image}">
{"".join(cards)}
<h2>Experiment and interpretation</h2><ul>
<li>Real data from 32 people, 166 walking takes and 664 camera streams. Four synchronized physical cameras; camera IDs are not fixed body-relative view angles because walking direction changes.</li>
<li>Both released FoundationGait encoders remain frozen. Four prespecified folds each reserve 8 people for testing, 6 for validation and 18 for fitting. Every person receives held-out test predictions; all tests use a fixed gallery of 32 identities.</li>
<li>Enroll from walking take s1. Query with s2–s4 for normal clothing, s5–s8 for changed clothes, and s9–s10 for backpacks. Every fused query groups the same subject and walking take; the gallery camera is excluded. All 12 single-camera, 12 two-camera and 4 three-camera configurations are evaluated.</li>
<li>Three fusion fitting seeds. Learned rows average three independently fitted heads’ accuracies, rather than ensemble predictions. Step-zero validation selection retains equal averaging. Quality normalization uses fitting identities only; the scorer receives frozen embeddings and six silhouette statistics.</li>
<li>Bracketed intervals are 95% probe-subject bootstrap intervals, conditional on the gallery, cross-validation assignment and fitted heads. They do not include uncertainty from refitting the folds. Only six people provide changed-clothes probes and seven provide backpack probes.</li>
<li>Full sequences are used per camera. Multi-camera methods therefore have more total observed frames; matched total frame-budget experiments were not performed. This is a custom fusion evaluation, not a reproduction of GPJATK’s original 3D recognition benchmark.</li>
</ul><p>Rank-5, paired gains, coverage and confidence bounds are in <a href="summary.csv">summary.csv</a>. Per-camera results are in <a href="camera-configurations.csv">camera-configurations.csv</a>. Selected training checkpoints are in <a href="selected-checkpoints.csv">selected-checkpoints.csv</a>.</p>
<p>Source: <a href="https://zenodo.org/records/15130800">official GPJATK release</a>; <a href="https://doi.org/10.1007/s11042-019-07945-y">Kwolek et al., 2019</a>. Data archives and feature caches remain on OSCAR. Protocol, source hashes, training logs and subject-level counts accompany this report.</p></html>'''
    (out / 'report.html').write_text(document)
    summary = {'insight': insight, 'adaptive_vs_equal_intervals': decisive,
               'adaptive_uniform_selected_fits': uniform_selected,
               'fusion_runtime_seconds': {m: r['elapsed_seconds'] for m, r in reports.items()},
               'extraction_runtime_seconds': {m: r['feature_manifest']['elapsed_seconds'] for m, r in reports.items()},
               'report_job_id': os.environ['SLURM_JOB_ID'], 'output': str(out)}
    (out / 'report-summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
