"""Four-fold, subject-disjoint GPJATK fusion with frozen encoder features."""
import argparse
import copy
import gzip
import hashlib
import itertools
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'reproduction/ccgr'))
from fusion import FixedCameraFusion, QualityAdaptiveFusion

CONDITIONS = ['normal', 'clothes', 'bag']
TAKES = [f's{i:02d}' for i in range(1, 11)]
CAMERAS = ['c1', 'c2', 'c3', 'c4']
CONDITION_INDEX = torch.tensor([0, 0, 0, 1, 1, 1, 1, 2, 2])


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.partial')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def distance(x, y):
    x, y = x.float().permute(2, 0, 1), y.float().permute(2, 0, 1)
    squared = x.square().sum(2)[:, :, None] + y.square().sum(2)[:, None] - 2 * torch.bmm(x, y.transpose(1, 2))
    return squared.clamp_min(1e-12).sqrt().mean(0)


class Bank:
    def __init__(self, cache, subjects):
        manifest = json.loads((cache / 'manifest.json').read_text())
        if not manifest['encoder_frozen'] or manifest['pilot_only']:
            raise ValueError('Need complete, frozen encoder features.')
        keys = json.loads((cache / 'keys.json').read_text())
        x, quality = np.load(cache / 'embeddings.npy'), np.load(cache / 'quality.npy')
        if len(x) != len(keys) or len(quality) != len(keys) or len(set(map(tuple, keys))) != len(keys):
            raise ValueError('Misaligned features/quality/sequence metadata.')
        self.subjects = subjects
        self.manifest = manifest
        self.x = torch.zeros(len(subjects), 10, 4, *x.shape[1:], device='cuda')
        self.q = torch.zeros(len(subjects), 10, 4, 6, device='cuda')
        self.valid = torch.zeros(len(subjects), 10, 4, dtype=torch.bool, device='cuda')
        for i, (sid, take, view) in enumerate(keys):
            index = (subjects.index(sid), TAKES.index(take), CAMERAS.index(view))
            self.x[index] = torch.as_tensor(x[i].astype(np.float32), device='cuda')
            self.q[index] = torch.as_tensor(quality[i], device='cuda')
            self.valid[index] = True
        if not torch.isfinite(self.x).all() or not torch.isfinite(self.q).all():
            raise ValueError('Non-finite cache.')
        if not self.valid[:, 0].all():
            raise ValueError('Every subject must have all four enrollment cameras.')

    def indices(self, subjects):
        return [self.subjects.index(s) for s in subjects]


def configurations(protocol, ks):
    return [(CAMERAS.index(row['gallery']), [CAMERAS.index(v) for v in row['probes']])
            for k in ks for row in protocol['camera_configurations'][str(k)]]


@torch.no_grad()
def evaluate(bank, query_ids, gallery_ids, heads, configs, weight_rows=None, fold=None):
    methods = ['single_matched', 'mean', 'distance_mean', *heads]
    shape = (len(configs), len(bank.subjects), 3)
    denominator = np.zeros(shape, np.float32)
    numerators = {m: np.zeros(shape, np.float32) for m in methods}
    rank5 = {m: np.zeros(shape, np.float32) for m in methods}
    scores_cache = {}
    ids = torch.tensor(query_ids, device='cuda')
    labels = ids.repeat_interleave(9)
    condition = CONDITION_INDEX.to('cuda').repeat(len(query_ids))
    for ci, (gallery_view, views) in enumerate(configs):
        if gallery_view in views or len(views) != len(set(views)):
            raise ValueError('Gallery/probe camera overlap or duplicate probe camera.')
        gallery = bank.x[gallery_ids, 0, gallery_view]
        gallery_labels = torch.tensor(gallery_ids, device='cuda')
        qx = bank.x[ids, 1:][:, :, views].reshape(-1, len(views), *bank.x.shape[-2:])
        qq = bank.q[ids, 1:][:, :, views].reshape(-1, len(views), 6)
        eligible = bank.valid[ids, 1:][:, :, views].all(-1).reshape(-1)
        positions = eligible.nonzero().flatten()
        if len(positions) == 0:
            continue
        qx, qq = qx[eligible], qq[eligible]
        qlabels, qcondition = labels[eligible], condition[eligible]
        view_tensor = torch.tensor(views, device='cuda')
        valid = torch.ones(qx.shape[:2], dtype=torch.bool, device='cuda')
        ds = []
        for v in views:
            key = (gallery_view, v)
            if key not in scores_cache:
                flat = bank.x[ids, 1:, v].reshape(-1, *bank.x.shape[-2:])
                scores_cache[key] = distance(flat, gallery)
            ds.append(scores_cache[key][eligible])
        ds = torch.stack(ds)
        predictions = {}
        for rank, destination in ((1, numerators), (5, rank5)):
            correct_single = torch.stack([
                (gallery_labels[d.topk(min(rank, len(gallery_ids)), largest=False).indices] == qlabels[:, None]).any(1).float()
                for d in ds]).mean(0)
            predictions[(rank, 'single_matched')] = correct_single
        distances = {'mean': distance(qx.mean(1), gallery), 'distance_mean': ds.mean(0)}
        for name, head in heads.items():
            head.eval()
            fused, weights = head(qx, view_tensor, valid, qq)
            distances[name] = distance(fused, gallery)
            if weight_rows is not None and name.startswith('adaptive_seed_') and len(views) > 1:
                for index, row in enumerate(weights.cpu().tolist()):
                    original = int(positions[index])
                    subject, take = bank.subjects[query_ids[original // 9]], TAKES[original % 9 + 1]
                    for v, weight in zip(views, row):
                        weight_rows.append({'fold': fold, 'method': name, 'subject': subject,
                                            'take': take, 'gallery': CAMERAS[gallery_view],
                                            'probes': '+'.join(CAMERAS[v] for v in views),
                                            'camera': CAMERAS[v], 'weight': weight})
        for name, d in distances.items():
            top = gallery_labels[d.topk(min(5, len(gallery_ids)), largest=False).indices]
            predictions[(1, name)] = (top[:, 0] == qlabels).float()
            predictions[(5, name)] = (top == qlabels[:, None]).any(1).float()
        qlabels_np, condition_np = qlabels.cpu().numpy(), qcondition.cpu().numpy()
        np.add.at(denominator[ci], (qlabels_np, condition_np), 1)
        for (rank, name), correct in predictions.items():
            destination = numerators if rank == 1 else rank5
            np.add.at(destination[name][ci], (qlabels_np, condition_np), correct.cpu().numpy())
    return numerators, rank5, denominator


def metric(numerator, denominator):
    counts = denominator.sum(1)
    totals = numerator.sum(1)
    result = []
    for c in range(3):
        mask = counts[:, c] > 0
        result.append(float(100 * (totals[mask, c] / counts[mask, c]).mean()) if mask.any() else None)
    return result


def fit(bank, fold, seed, method, protocol, output):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    fitting, validation = bank.indices(fold['fit']), bank.indices(fold['validation'])
    head = (FixedCameraFusion(4) if method == 'learned'
            else QualityAdaptiveFusion(4, bank.x.shape[-2]))
    head = head.cuda()
    if method == 'adaptive':
        head.fit_quality_normalization(bank.q[fitting], bank.valid[fitting])
    lr = protocol['fixed_learning_rate' if method == 'learned' else 'adaptive_learning_rate']
    optimizer = torch.optim.Adam(head.parameters(), lr=lr)
    configs = configurations(protocol, (2, 3))
    def validate():
        n, _, den = evaluate(bank, validation, validation, {'candidate': head}, configs)
        values = metric(n['candidate'], den)
        return values, float(np.mean([v for v in values if v is not None]))
    initial, best_score = validate()
    best, best_step = copy.deepcopy(head.state_dict()), 0
    history = [{'step': 0, 'validation_rank1': initial, 'selection_score': best_score}]
    availability = bank.valid.cpu().numpy()
    candidate_cache = {}
    for step in range(1, protocol['training_steps'] + 1):
        gallery_view = int(rng.integers(4))
        k = int(rng.choice([2, 3]))
        views = sorted(rng.choice([v for v in range(4) if v != gallery_view], k, replace=False).tolist())
        cache_key = tuple(views)
        if cache_key not in candidate_cache:
            candidates = []
            for take in range(1, 10):
                eligible = [sid for sid in fitting if availability[sid, take, views].all()]
                if len(eligible) >= 2:
                    candidates.append((take, eligible))
            candidate_cache[cache_key] = candidates
        candidates = candidate_cache[cache_key]
        if not candidates:
            raise ValueError('No valid fitting triplets.')
        take, eligible = candidates[int(rng.integers(len(candidates)))]
        selected = rng.choice(eligible, min(16, len(eligible)), replace=False).tolist()
        x, quality = bank.x[selected, take][:, views], bank.q[selected, take][:, views]
        valid = torch.ones(x.shape[:2], dtype=torch.bool, device='cuda')
        head.train()
        query, _ = head(x, torch.tensor(views, device='cuda'), valid, quality)
        gallery = bank.x[fitting, 0, gallery_view]
        d = distance(query, gallery)
        same = torch.tensor(selected, device='cuda')[:, None] == torch.tensor(fitting, device='cuda')[None]
        positive = d.masked_fill(~same, torch.inf).min(1).values
        negative = d.masked_fill(same, torch.inf).min(1).values
        logits = head.logits if method == 'learned' else head.camera_logits
        loss = torch.relu(protocol['margin'] + positive - negative).mean() + protocol['logit_penalty'] * logits.square().mean()
        if not torch.isfinite(loss):
            raise ValueError('Non-finite fusion loss.')
        optimizer.zero_grad()
        loss.backward()
        if not all(p.grad is None or torch.isfinite(p.grad).all() for p in head.parameters()):
            raise ValueError('Non-finite fusion gradient.')
        optimizer.step()
        if step % protocol['validation_every'] == 0:
            values, score = validate()
            history.append({'step': step, 'loss': float(loss.detach()), 'validation_rank1': values, 'selection_score': score})
            if score > best_score + 1e-8:
                best, best_step, best_score = copy.deepcopy(head.state_dict()), step, score
    head.load_state_dict(best)
    head.eval()
    torch.save(best, output / f'fold-{fold["fold"]}-{method}-seed-{seed}.pt')
    write_json(output / f'fold-{fold["fold"]}-{method}-seed-{seed}.json',
               {'fold': fold, 'method': method, 'seed': seed, 'selected_step': best_step,
                'selected_validation_score': best_score, 'history': history,
                'encoder_frozen': True, 'parameters': sum(p.numel() for p in head.parameters())})
    print(f'Fold {fold["fold"]} {method} seed {seed}: selected step {best_step}, validation {best_score:.3f}', flush=True)
    return head


def bootstrap(numerators, denominator, repeats=2000):
    rng = np.random.default_rng(20261204)
    n = denominator.shape[1]
    weights = rng.multinomial(n, np.full(n, 1/n), size=repeats).astype(np.float32)
    den = np.einsum('csq,bs->bcq', denominator, weights)
    valid = (den > 0).all((1, 2))
    den, weights = den[valid], weights[valid]
    draws = {name: 100 * (np.einsum('csq,bs->bcq', array, weights) / den).mean(1)
             for name, array in numerators.items()}
    result = {}
    for name, values in draws.items():
        result[name] = {'rank1_ci95': np.quantile(values, [0.025, 0.975], axis=0).T.tolist(),
                        **{f'delta_vs_{ref}_ci95_pp': np.quantile(values - draws[ref], [0.025, 0.975], axis=0).T.tolist()
                           for ref in ['single_matched', 'mean', 'distance_mean']}}
    return {'attempted_draws': repeats, 'nonempty_draws': int(valid.sum()), 'methods': result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--mode', choices=['zeroshot', 'zeroshot013'], required=True)
    args = parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not torch.cuda.is_available():
        raise RuntimeError('Use an OSCAR GPU allocation.')
    torch.set_num_threads(2)
    root = args.work / 'gpjatk'
    output = root / 'results' / args.mode
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'COMPLETE').exists():
        print('Completed experiment exists; reuse it.', flush=True)
        return
    protocol_path = root / 'locked-protocol.json'
    protocol = json.loads(protocol_path.read_text())
    prepared = json.loads((root / 'prepared.json').read_text())
    bank = Bank(root / 'features' / args.mode, prepared['subjects'])
    if bank.manifest['protocol_sha256'] != hashlib.sha256(protocol_path.read_bytes()).hexdigest():
        raise ValueError('Feature cache protocol mismatch.')
    configs = configurations(protocol, (1, 2, 3))
    all_n, all_r5, denominator, weight_rows = {}, {}, None, []
    started = time.monotonic()
    for fold in protocol['folds']:
        fitting, validation, test = map(set, (fold['fit'], fold['validation'], fold['test']))
        if fitting & validation or fitting & test or validation & test:
            raise ValueError('Identity leakage between fitting, validation and test.')
        heads = {f'{method}_seed_{seed}': fit(bank, fold, seed, method, protocol, output)
                 for method in ['learned', 'adaptive'] for seed in protocol['training_seeds']}
        n, r5, den = evaluate(bank, bank.indices(fold['test']), list(range(len(bank.subjects))),
                              heads, configs, weight_rows=weight_rows, fold=fold['fold'])
        for name in n:
            if name not in all_n:
                all_n[name], all_r5[name] = np.zeros_like(n[name]), np.zeros_like(r5[name])
            all_n[name] += n[name]
            all_r5[name] += r5[name]
        denominator = den if denominator is None else denominator + den
    for method in ['learned', 'adaptive']:
        for source in [all_n, all_r5]:
            source[method + '_seed_average'] = np.mean([source[f'{method}_seed_{seed}'] for seed in protocol['training_seeds']], axis=0)
    single_mask = np.array([len(v) == 1 for _, v in configs])
    for source in (all_n, all_r5):
        for name, values in source.items():
            np.testing.assert_allclose(values[single_mask], source['single_matched'][single_mask], atol=1e-6,
                                       err_msg=f'K=1 fusion equivalence failed: {name}')
    report = {'mode': args.mode, 'conditions': CONDITIONS, 'protocol': protocol,
              'feature_manifest': bank.manifest, 'elapsed_seconds': time.monotonic() - started,
              'slurm_job_id': os.environ['SLURM_JOB_ID'], 'results': {}}
    for k in (1, 2, 3):
        mask = np.array([len(v) == k for _, v in configs])
        n, r5, den = {m: a[mask] for m, a in all_n.items()}, {m: a[mask] for m, a in all_r5.items()}, denominator[mask]
        report['results'][str(k)] = {'configurations': int(mask.sum()),
            'rank1': {m: metric(a, den) for m, a in n.items()},
            'rank5': {m: metric(a, den) for m, a in r5.items()},
            'bootstrap': bootstrap(n, den),
            'eligible_subjects_per_condition': ((den.sum(0) > 0).sum(0)).tolist()}
        np.savez_compressed(output / f'k{k}-subject-counts.npz', denominator=den,
                            **{'rank1_' + m: a for m, a in n.items()}, **{'rank5_' + m: a for m, a in r5.items()})
    import csv
    with gzip.open(output / 'adaptive-weights.csv.gz', 'wt') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(weight_rows[0]))
        writer.writeheader()
        writer.writerows(weight_rows)
    write_json(output / 'results.json', report)
    (output / 'COMPLETE').write_text('Complete: real GPJATK evaluation; see results.json.\n')
    print(json.dumps({k: v for k, v in report.items() if k not in ('protocol', 'results')}, indent=2), flush=True)


if __name__ == '__main__':
    main()
