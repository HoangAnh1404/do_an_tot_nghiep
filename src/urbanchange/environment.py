"""Capture the interpreter and unmodified upstream revision for every run."""
import importlib.metadata
import platform
import subprocess
import sys
from datetime import datetime, timezone

import torch

from .config import resolve_path, write_json


def capture_environment(output=None, repo='ChangeFormer'):
    repo_path = resolve_path(repo)

    def git(*args):
        result = subprocess.run(['git', '-c', 'safe.directory=' + repo_path.as_posix(),
                                 '-C', str(repo_path)] + list(args),
                                capture_output=True, text=True)
        return result.stdout.strip() if result.returncode == 0 else result.stderr.strip()

    result = {
        'captured_utc': datetime.now(timezone.utc).isoformat(),
        'python_executable': sys.executable, 'python': sys.version,
        'platform': platform.platform(), 'torch': torch.__version__,
        'torch_cuda_runtime': torch.version.cuda,
        'cuda_available': torch.cuda.is_available(),
        'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        'gpu_vram_bytes': torch.cuda.get_device_properties(0).total_memory if torch.cuda.is_available() else None,
        'changeformer_repo': str(repo_path), 'changeformer_commit': git('rev-parse', 'HEAD'),
        'changeformer_worktree_status': git('status', '--short'),
        'changeformer_remote': git('remote', '-v'),
        'packages': {d.metadata['Name']: d.version for d in importlib.metadata.distributions()},
    }
    if output:
        write_json(output, result)
    return result
