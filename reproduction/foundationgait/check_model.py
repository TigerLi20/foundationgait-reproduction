#!/usr/bin/env python3
"""Strictly load verified authors' weights, then exercise inference on synthetic input.

This checks software compatibility, not recognition accuracy.
"""
import argparse
from pathlib import Path
import sys

from prepare import CHECKPOINTS, ROOT, verify

sys.path.insert(0, str(ROOT / 'opengait'))

import torch
import yaml
from modeling import models
from utils.msg_manager import MessageManager


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    checkpoint = Path(cfg['evaluator_cfg']['restore_hint'])
    mode = next(k for k, spec in CHECKPOINTS.items() if Path(spec['path']).name == checkpoint.name)
    verify(checkpoint, CHECKPOINTS[mode])
    cls = getattr(models, cfg['model_cfg']['model'])
    # Build just the network, avoiding dataset/distributed initialization.
    model = cls.__new__(cls)
    torch.nn.Module.__init__(model)
    model.cfgs = cfg
    model.msg_mgr = MessageManager()
    model.msg_mgr.init_logger(str(ROOT / 'output/reproduction-smoke'), False)
    model.build_network(cfg['model_cfg'])
    state = torch.load(checkpoint, map_location='cpu', weights_only=False)
    model.load_state_dict(state['model'], strict=True)
    del state
    model = model.to(args.device).eval()
    torch.manual_seed(0)
    sample = torch.rand(1, 8, 64, 44, device=args.device)
    lengths = torch.tensor([[8]], dtype=torch.int32, device=args.device)
    with torch.inference_mode():
        result = model(([sample], None, ['synthetic'], ['synthetic'], lengths))
    embedding = result['inference_feat']['embeddings']
    expected = (1, 256 if mode == 'finetuned' else 512, 31)
    assert tuple(embedding.shape) == expected, (embedding.shape, expected)
    assert torch.isfinite(embedding).all(), 'Non-finite embedding'
    print(f'SHA256 verified; strict load succeeded; {mode} synthetic inference: {tuple(embedding.shape)}')
    print('This is a compatibility check. Dataset accuracy has not been measured by this check.')


if __name__ == '__main__':
    main()
