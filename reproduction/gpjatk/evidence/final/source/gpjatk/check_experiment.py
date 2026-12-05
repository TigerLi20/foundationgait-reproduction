"""Synthetic checks of retrieval, eligibility, ranks and fusion equivalence."""
from types import SimpleNamespace
import json
import numpy as np
import torch
from experiment import distance, evaluate, configurations
from fusion import FixedCameraFusion, QualityAdaptiveFusion


def main():
    torch.set_num_threads(2)
    torch.manual_seed(1729)
    a, b = torch.randn(4, 7, 3, device='cuda'), torch.randn(6, 7, 3, device='cuda')
    reference = torch.stack([torch.cdist(a[:, :, p], b[:, :, p]) for p in range(3)]).mean(0)
    torch.testing.assert_close(distance(a, b), reference, atol=1e-5, rtol=1e-5)
    x = torch.eye(5, device='cuda')[:, None, None, :, None].expand(5, 10, 4, 5, 3).clone()
    quality = torch.randn(5, 10, 4, 6, device='cuda')
    valid = torch.ones(5, 10, 4, dtype=torch.bool, device='cuda')
    bank = SimpleNamespace(x=x, q=quality, valid=valid, subjects=[str(i) for i in range(5)])
    fixed = FixedCameraFusion(4).cuda()
    adaptive = QualityAdaptiveFusion(4, 5).cuda()
    adaptive.fit_quality_normalization(quality[:3], valid[:3])
    heads = {'learned_seed_1': fixed, 'adaptive_seed_1': adaptive}
    configs = [(0, [1]), (0, [1, 2]), (0, [1, 2, 3])]
    numerators, rank5, den = evaluate(bank, list(range(5)), list(range(5)), heads, configs)
    for name in numerators:
        np.testing.assert_allclose(numerators[name], den)
        np.testing.assert_allclose(rank5[name], den)
    assert den[0].sum(0).tolist() == [15., 20., 10.]
    valid[4, 4, 1] = False
    n, _, den = evaluate(bank, list(range(5)), list(range(5)), heads, configs)
    assert den[1].sum(0).tolist() == [15., 19., 10.]
    for name in n:
        np.testing.assert_allclose(n[name], den)
    n, r5, den = evaluate(bank, [3, 4], [0, 1, 2], heads, configs)
    assert den.sum() > 0
    for name in n:
        assert not n[name].any() and not r5[name].any()
    try:
        evaluate(bank, [0], [0, 1], heads, [(0, [0, 1])])
    except ValueError:
        pass
    else:
        raise AssertionError('Overlapping gallery/probe cameras accepted.')
    print(json.dumps({'status': 'passed', 'synthetic_only': True,
                      'checks': ['distance agrees with direct cdist', 'known-label Rank-1 and Rank-5',
                                 'all methods equal at uniform initialization',
                                 'matched missing-camera eligibility', 'absent enrollment remains failure',
                                 'gallery/probe camera exclusion']}), flush=True)


if __name__ == '__main__':
    main()
