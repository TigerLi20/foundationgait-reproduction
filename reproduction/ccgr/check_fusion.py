"""CPU correctness and learnability checks; these are NOT recognition results."""
import json
import torch
from fusion import FixedCameraFusion, QualityAdaptiveFusion, silhouette_quality


def main():
    torch.set_num_threads(1)
    torch.manual_seed(1729)
    x = torch.randn(12, 3, 8, 4)
    quality = torch.randn(12, 3, 6)
    valid = torch.ones(12, 3, dtype=torch.bool)
    views = torch.tensor([0, 2, 4])
    head = QualityAdaptiveFusion(5, 8)
    head.fit_quality_normalization(quality, valid)
    fixed = FixedCameraFusion(5)
    for model in (head, fixed):
        fused, weights = model(x, views, valid, quality)
        torch.testing.assert_close(fused, x.mean(1))
        permutation = torch.tensor([2, 0, 1])
        permuted, _ = model(x[:, permutation], views[permutation], valid[:, permutation], quality[:, permutation])
        torch.testing.assert_close(permuted, fused)
        missing = valid.clone()
        missing[:, 1:] = False
        corrupted = x.clone()
        corrupted[:, 1:] = torch.nan
        output, w = model(corrupted, views, missing, quality)
        torch.testing.assert_close(output, x[:, 0])
        assert not w[:, 1:].any()
        try:
            model(x, views, torch.zeros_like(valid), quality)
        except ValueError:
            pass
        else:
            raise AssertionError('All-missing camera groups must fail.')

    # Learn reliability when the useful camera changes on every sample. Held-out
    # synthetic samples verify instance adaptation rather than a camera prior.
    def examples(n):
        labels = torch.randint(8, (n,))
        reliable = torch.randint(3, (n,))
        features = torch.randn(n, 3, 8, 1) * 3
        features[torch.arange(n), reliable, :, 0] = torch.nn.functional.one_hot(labels, 8).float() * 3
        q = torch.zeros(n, 3, 6)
        q[torch.arange(n), reliable, 0] = 1
        return features, q, labels, reliable

    train_x, train_q, labels, _ = examples(256)
    model = QualityAdaptiveFusion(3, 8, hidden=16)
    mask = torch.ones(256, 3, dtype=torch.bool)
    model.fit_quality_normalization(train_q, mask)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.03)
    for _ in range(120):
        output, _ = model(train_x, torch.arange(3), mask, train_q)
        loss = torch.nn.functional.cross_entropy(output.squeeze(-1), labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    test_x, test_q, test_labels, reliable = examples(256)
    with torch.no_grad():
        output, weights = model(test_x, torch.arange(3), mask, test_q)
        selection_rate = (weights.argmax(1) == reliable).float().mean().item()
        accuracy = (output.squeeze(-1).argmax(1) == test_labels).float().mean().item()
        assert selection_rate > 0.95 and accuracy > 0.95
    s = torch.zeros(4, 8, 8)
    s[:, 2:6, 2:6] = 1
    stats = silhouette_quality(s)
    assert stats.shape == (6,) and torch.isfinite(stats).all()
    assert stats[2] == 0 and stats[3] == 0 and stats[4] == 1 and stats[5] == 0
    print(json.dumps({'status': 'passed', 'checks': ['uniform initialization',
          'camera permutation invariance', 'missing-view masking with NaNs',
          'all-missing rejection', 'held-out synthetic reliability learning',
          'silhouette quality measurements'], 'synthetic_only': True}))


if __name__ == '__main__':
    main()
