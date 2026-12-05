"""Verify that Slurm exposes one usable allocated GPU before model loading."""
import json
import os
import torch

if not os.environ.get('SLURM_JOB_ID'):
    raise RuntimeError('GPU work requires a Slurm allocation.')
count = torch.cuda.device_count()
if count != 1:
    raise RuntimeError(f'Expected one Slurm-visible GPU, got {count}; do not select an unallocated GPU.')
free, total = torch.cuda.mem_get_info(0)
print(json.dumps({'slurm_job_id': os.environ['SLURM_JOB_ID'],
                  'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'),
                  'slurm_job_gpus': os.environ.get('SLURM_JOB_GPUS'),
                  'device_order': os.environ.get('CUDA_DEVICE_ORDER'),
                  'gpu': torch.cuda.get_device_name(0), 'free_GiB': free / 1024**3,
                  'total_GiB': total / 1024**3}), flush=True)
if free < 8 * 1024**3:
    raise RuntimeError('Allocated GPU has less than 8 GiB free; use another allocation.')
