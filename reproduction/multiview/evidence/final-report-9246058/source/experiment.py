#!/usr/bin/env python3
"""Train eleven camera logits and evaluate locked, view-disjoint CASIA-B fusion."""
import argparse
from collections import defaultdict
import hashlib
import itertools
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

TAKES = [f'nm-{i:02d}' for i in range(1, 7)] + ['bg-01', 'bg-02', 'cl-01', 'cl-02']
CONDITIONS = ['NM', 'BG', 'CL']
PROBES = [4, 5, 6, 7, 8, 9]
VIEWS = [f'{v:03d}' for v in range(0, 181, 18)]


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.partial')
    temp.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def distance(x, y):
    """Mean Euclidean distance over body parts, in float32 for every custom row."""
    xp = x.permute(2, 0, 1).contiguous()
    yp = y.permute(2, 0, 1).contiguous()
    squared = xp.square().sum(2)[:, :, None] + yp.square().sum(2)[:, None, :] - 2 * torch.bmm(xp, yp.transpose(1, 2))
    return squared.clamp_min(1e-12).sqrt().mean(0)


def fuse(x, views, logits):
    indices = torch.as_tensor(views, device=x.device)
    weights = logits[indices].softmax(0)
    return (x * weights.view(*([1] * (x.ndim - 3)), len(views), 1, 1)).sum(-3)


class Bank:
    def __init__(self, features, valid, subjects):
        self.x, self.valid, self.subjects = features, valid, subjects
        self.n = len(subjects)

    @classmethod
    def load(cls, cache):
        manifest = json.loads((cache / 'manifest.json').read_text())
        if manifest.get('encoder_frozen') is not True:
            raise ValueError('Cache does not certify frozen extraction.')
        keys = json.loads((cache / 'keys.json').read_text())
        source = np.load(cache / 'embeddings.npy', mmap_mode='r')
        subjects = [f'{i:03d}' for i in range(1, 125)]
        if len(keys) != len(source) or len(set(map(tuple, keys))) != len(keys):
            raise ValueError('Feature/key misalignment or duplicate keys.')
        dense = np.zeros((124, 10, 11, *source.shape[1:]), dtype=np.float32)
        valid = np.zeros((124, 10, 11), dtype=bool)
        indices = tuple(np.array(v) for v in zip(*[(subjects.index(s), TAKES.index(t), VIEWS.index(v)) for s, t, v in keys]))
        dense[indices] = source
        valid[indices] = True
        if not np.isfinite(dense).all():
            raise ValueError('Non-finite features.')
        return cls(torch.from_numpy(dense).cuda(), torch.from_numpy(valid).cuda(), subjects)

    def subset(self, start, stop):
        return Bank(self.x[start:stop], self.valid[start:stop], self.subjects[start:stop])

    def gallery(self, g):
        features = self.x[:, :4, g].reshape(-1, *self.x.shape[-2:])
        valid = self.valid[:, :4, g].reshape(-1)
        labels = torch.arange(self.n, device=self.x.device).repeat_interleave(4)
        if not valid.any():
            raise ValueError(f'No enrollment sequences for gallery angle {VIEWS[g]}.')
        return features, valid, labels


def configurations(ks, validation=False):
    result = []
    rng = np.random.default_rng(1729)
    for g in range(11):
        others = [v for v in range(11) if v != g]
        for k in ks:
            combos = list(itertools.combinations(others, k))
            if validation:
                combos = [combos[int(rng.integers(len(combos)))]]
            result.extend((g, v) for v in combos)
    return result


@torch.no_grad()
def evaluate(bank, heads, configs, output=None):
    """Macro-average configurations; preserve subject clusters and matched masks."""
    methods = ['single_matched', 'mean', 'distance_mean'] + list(heads)
    numerators = {m: np.zeros((len(configs), bank.n, 3), np.float32) for m in methods}
    denominator = np.zeros((len(configs), bank.n, 3), np.float32)
    counts = np.zeros((len(configs), 3), np.int32)
    query_labels = torch.arange(bank.n, device=bank.x.device).repeat_interleave(6)
    # Cache uncombined matching evidence once per gallery/probe angle.
    single_distances = {}
    uniform = torch.zeros(11, device=bank.x.device)
    last_g = None
    for ci, (g, views) in enumerate(configs):
        if g in views or len(set(views)) != len(views):
            raise ValueError('Invalid cross-view camera set.')
        gallery, gallery_valid, gallery_labels = bank.gallery(g)
        if g != last_g:
            single_distances.clear()
            last_g = g
        query_valid = bank.valid[:, PROBES][:, :, list(views)].all(2)
        for v in views:
            if v not in single_distances:
                q = bank.x[:, PROBES, v].reshape(-1, *bank.x.shape[-2:])
                d = distance(q, gallery)
                d[:, ~gallery_valid] = torch.inf
                single_distances[v] = d
        ds = torch.stack([single_distances[v] for v in views])
        correct = {'single_matched': torch.stack([(gallery_labels[d.argmin(1)] == query_labels).float() for d in ds]).mean(0),
                   'distance_mean': (gallery_labels[ds.mean(0).argmin(1)] == query_labels).float()}
        q = bank.x[:, PROBES][:, :, list(views)]
        for method, logits in [('mean', uniform), *heads.items()]:
            fused = fuse(q, views, logits).reshape(-1, *bank.x.shape[-2:])
            d = distance(fused, gallery)
            d[:, ~gallery_valid] = torch.inf
            correct[method] = (gallery_labels[d.argmin(1)] == query_labels).float()
        mask = query_valid.reshape(bank.n, 3, 2).cpu().numpy()
        denominator[ci] = mask.sum(2)
        counts[ci] = denominator[ci].sum(0)
        for method, values in correct.items():
            values = values.reshape(bank.n, 3, 2).cpu().numpy()
            numerators[method][ci] = (values * mask).sum(2)
        if output and (ci + 1) % 100 == 0:
            print(f'Evaluated {ci+1}/{len(configs)} camera configurations.', flush=True)
    if np.any(counts == 0):
        raise ValueError('An evaluated condition/configuration has no eligible probes.')
    seed_methods = [m for m in numerators if m.startswith('learned_seed_')]
    if seed_methods:
        # Mean accuracy across independently trained heads, not prediction ensembling.
        numerators['learned_seed_average'] = np.mean([numerators[m] for m in seed_methods], axis=0)
    metrics = {m: (100 * (num.sum(1) / counts).mean(0)).tolist() for m, num in numerators.items()}
    if output:
        arrays = {'denominator': denominator, **{'numerator_' + m: n for m, n in numerators.items()}}
        np.savez_compressed(output / 'subject-prediction-counts.npz', **arrays)
        write_json(output / 'camera-configurations.json', [{'gallery': VIEWS[g], 'probes': [VIEWS[v] for v in views]} for g, views in configs])
    return metrics, numerators, denominator


def fit(bank, validation, seed, out, max_steps):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    logits = torch.nn.Parameter(torch.zeros(11, device=bank.x.device))
    optimizer = torch.optim.Adam([logits], lr=0.01)
    configs = configurations([2, 3], validation=True)
    initial = evaluate(validation, {'learned': logits.detach()}, configs)[0]['learned']
    best_score, best_step, best = float(np.mean(initial)), 0, logits.detach().clone()
    records = [{'step': 0, 'validation': initial, 'mean_rank1': best_score}]
    stop = min(500, max_steps)
    step = 0
    started = time.monotonic()
    while step < stop:
        step += 1
        g = int(rng.integers(11))
        k = int(rng.choice([2, 3]))
        views = sorted(rng.choice([v for v in range(11) if v != g], k, replace=False).tolist())
        condition = (step - 1) % 3
        take = int(rng.choice(PROBES[condition * 2:condition * 2 + 2]))
        eligible = (bank.valid[:, take, views].all(1) & bank.valid[:, :4, g].any(1)).nonzero().flatten().cpu().numpy()
        if len(eligible) < 2:
            raise ValueError('Too few eligible training identities.')
        subjects = torch.as_tensor(rng.choice(eligible, min(16, len(eligible)), replace=False), device=bank.x.device)
        x = bank.x[subjects, take][:, views]
        q = fuse(x, views, logits)
        gallery = bank.x[subjects, :4, g].reshape(-1, *bank.x.shape[-2:])
        gallery_valid = bank.valid[subjects, :4, g].reshape(-1)
        d = distance(q, gallery)
        labels = torch.arange(len(subjects), device=bank.x.device)
        same = labels[:, None] == labels.repeat_interleave(4)[None, :]
        pos = d.masked_fill(~(same & gallery_valid[None]), torch.inf).min(1).values
        neg = d.masked_fill(same | ~gallery_valid[None], torch.inf).min(1).values
        loss = torch.relu(0.2 + pos - neg).mean() + 0.01 * logits.square().mean()
        if not torch.isfinite(loss):
            raise ValueError('Non-finite training loss.')
        optimizer.zero_grad()
        loss.backward()
        if not torch.isfinite(logits.grad).all():
            raise ValueError('Non-finite camera gradient.')
        optimizer.step()
        if step % 100 == 0 or step == stop:
            val = evaluate(validation, {'learned': logits.detach()}, configs)[0]['learned']
            score = float(np.mean(val))
            if score > best_score + 1e-8:
                best_score, best_step, best = score, step, logits.detach().clone()
            row = {'step': step, 'loss': float(loss.detach()), 'validation': val, 'mean_rank1': score}
            records.append(row)
            print(f'Seed {seed}: {json.dumps(row)}', flush=True)
            write_json(out / f'training-seed-{seed}.json', records)
        # Extend only when validation selected a late improving pilot checkpoint.
        if step == 500 and best_step >= 400 and best_score > np.mean(initial) + 1e-8:
            stop = max_steps
    result = {'seed': seed, 'trainable_parameters': 11, 'encoder_frozen': True,
              'training_subjects': bank.subjects, 'validation_subjects': validation.subjects,
              'selected_step': best_step, 'steps_run': step, 'selected_validation_mean_rank1': best_score,
              'camera_logits': best.cpu().tolist(), 'all_camera_softmax': best.softmax(0).cpu().tolist(),
              'optimizer': 'Adam', 'learning_rate': 0.01, 'margin': 0.2, 'logit_l2': 0.01,
              'elapsed_seconds': time.monotonic() - started}
    write_json(out / f'head-seed-{seed}.json', result)
    return best


def bootstrap(numerators, denominator, repetitions=1000):
    rng = np.random.default_rng(20261117)
    weights = rng.multinomial(denominator.shape[1], np.ones(denominator.shape[1]) / denominator.shape[1], size=repetitions).astype(np.float32)
    # Evaluate each draw with a fixed original gallery and clustered probe subjects.
    den = np.einsum('csp,bs->bcp', denominator, weights, optimize=True)
    if np.any(den == 0):
        raise ValueError('Bootstrap draw has no eligible probes in a configuration.')
    samples = {m: 100 * (np.einsum('csp,bs->bcp', n, weights, optimize=True) / den).mean(1) for m, n in numerators.items()}
    result = {}
    for method, scores in samples.items():
        row = {'rank1_ci95': np.quantile(scores, [0.025, 0.975], axis=0).T.tolist()}
        for reference in ['single_matched', 'mean']:
            row[f'delta_vs_{reference}_ci95_pp'] = np.quantile(scores - samples[reference], [0.025, 0.975], axis=0).T.tolist()
        result[method] = row
    return result


def self_check():
    torch.manual_seed(9)
    x = torch.randn(5, 3, 7, 4, device='cuda')
    logits = torch.zeros(11, device='cuda')
    assert torch.allclose(fuse(x, [0, 2, 4], logits), x.mean(1))
    assert torch.allclose(fuse(x[:, [2, 0, 1]], [4, 0, 2], logits), x.mean(1), atol=1e-6)
    assert torch.allclose(fuse(x[:, :1], [0], logits), x[:, 0])
    a, b = torch.randn(3, 7, 4, device='cuda'), torch.randn(6, 7, 4, device='cuda')
    reference = torch.stack([torch.cdist(a[:, :, p], b[:, :, p]) for p in range(4)]).mean(0)
    assert torch.allclose(distance(a, b), reference, atol=1e-5)
    for g, views in configurations([1, 2, 3]):
        assert g not in views and len(set(views)) == len(views)
    # Exercise metadata grouping, exclusion and matched coverage, not just fusion algebra.
    artificial = torch.zeros(4, 10, 11, 8, 3, device='cuda')
    for s in range(4):
        artificial[s, :, :, s] = 5
    available = torch.ones(4, 10, 11, device='cuda', dtype=torch.bool)
    available[0, 4, 0] = False
    bank = Bank(artificial, available, ['synthetic-' + str(s) for s in range(4)])
    metrics, numerators, denominator = evaluate(bank, {'equal_logits': logits}, [(1, (0, 2))])
    assert denominator.sum((0, 1)).tolist() == [7, 8, 8]
    assert all(np.allclose(row, 100) for row in metrics.values())
    assert np.array_equal(numerators['mean'], numerators['equal_logits'])
    ci = bootstrap(numerators, denominator, repetitions=30)
    assert np.allclose(ci['mean']['delta_vs_single_matched_ci95_pp'], 0)
    # Match upstream behavior: absent enrollment identities remain failed queries,
    # rather than being silently removed from the denominator.
    bank.valid[1, :4, 1] = False
    _, missing_counts, missing_denominator = evaluate(bank, {}, [(1, (0, 2))])
    assert np.array_equal(missing_denominator, denominator)
    assert np.allclose(missing_counts['mean'][:, 1], 0)
    learnable = torch.nn.Parameter(torch.zeros(11, device='cuda'))
    distance(fuse(x, [0, 2, 4], learnable), b).sum().backward()
    assert torch.isfinite(learnable.grad).all() and learnable.grad.abs().sum() > 0
    print('Fusion and metric correctness checks passed on OSCAR GPU.', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work', type=Path, required=True)
    p.add_argument('--mode', choices=['zeroshot', 'zeroshot013'], required=True)
    p.add_argument('--max-steps', type=int, default=2000)
    args = p.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not str(args.work.resolve()).startswith('/oscar/'):
        raise RuntimeError('All experiment compute must run in an OSCAR allocation.')
    torch.set_num_threads(int(os.environ.get('SLURM_CPUS_PER_TASK', '4')))
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    self_check()
    work = args.work.resolve()
    cache = work / 'multiview/features' / args.mode
    out = work / 'multiview/runs' / f'{args.mode}-{os.environ["SLURM_JOB_ID"]}'
    out.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    bank = Bank.load(cache)
    fit_bank, val_bank, test_bank = bank.subset(0, 60), bank.subset(60, 74), bank.subset(74, 124)
    assert not (set(fit_bank.subjects) | set(val_bank.subjects)) & set(test_bank.subjects)
    protocol = {'fit_subjects': fit_bank.subjects, 'validation_subjects': val_bank.subjects,
                'test_subjects': test_bank.subjects, 'ks': [1, 2, 3], 'seeds': [1, 2, 3],
                'max_training_steps': args.max_steps, 'validation_camera_configurations': configurations([2, 3], True),
                'test_camera_configurations': configurations([1, 2, 3]),
                'metric': 'float32 mean body-part Euclidean distance; same for every custom row',
                'missing_views': 'complete K views required; matched singles use same query takes',
                'missing_enrollment': 'queries without a correct gallery reference count as failures, as in upstream evaluation',
                'normalization': 'none', 'gallery': 'separate NM01-04 at one disjoint angle',
                'cache_manifest': json.loads((cache / 'manifest.json').read_text()),
                'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    with (cache / 'embeddings.npy').open('rb') as stream:
        protocol['feature_cache_sha256'] = hashlib.file_digest(stream, 'sha256').hexdigest()
    protocol['feature_keys_sha256'] = hashlib.sha256((cache / 'keys.json').read_bytes()).hexdigest()
    write_json(out / 'locked-protocol.json', protocol)
    heads = {f'learned_seed_{seed}': fit(fit_bank, val_bank, seed, out, args.max_steps) for seed in [1, 2, 3]}
    results = {'mode': args.mode, 'conditions': CONDITIONS, 'host': os.uname().nodename,
               'job_id': os.environ['SLURM_JOB_ID'], 'settings': protocol, 'by_k': {}}
    for k in [1, 2, 3]:
        directory = out / f'k{k}'
        directory.mkdir()
        metrics, numerators, denominator = evaluate(test_bank, heads, configurations([k]), directory)
        if k == 1:
            for method, scores in metrics.items():
                if not np.allclose(scores, metrics['single_matched'], atol=1e-5):
                    raise ValueError(f'K=1 must reduce to the same matcher for every method: {method}')
            upstream = protocol['cache_manifest']['upstream_test_metrics']
            for condition, observed in zip(CONDITIONS, metrics['single_matched']):
                target = upstream[f'scalar/test_accuracy/{condition}@R1']
                if abs(observed - target) > 0.02:
                    raise ValueError(f'K=1 grouping/metric mismatch for {condition}: {observed} vs {target}')
        intervals = bootstrap(numerators, denominator)
        learned = np.array([metrics[m] for m in heads])
        row = {'rank1_percent': metrics, 'uncertainty': intervals,
               'learned_seed_mean_percent': learned.mean(0).tolist(),
               'learned_seed_std_pp': learned.std(0, ddof=1).tolist(),
               'delta_vs_matched_single_pp': {m: (np.array(v) - metrics['single_matched']).tolist() for m, v in metrics.items()},
               'query_observations_per_condition': denominator.sum((0, 1)).astype(int).tolist(),
               'camera_configurations': len(denominator)}
        results['by_k'][str(k)] = row
        write_json(directory / 'metrics.json', row)
        write_json(out / 'results.json', results)
        print(f'K={k}: {json.dumps(row)}', flush=True)
    results['elapsed_seconds'] = time.monotonic() - started
    write_json(out / 'results.json', results)
    (out / 'COMPLETE').write_text('All three seeds and K=1,2,3 completed.\n')
    print(f'Completed {out}', flush=True)


if __name__ == '__main__':
    main()
