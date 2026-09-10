"""Record scan software/source identity without creating a CUDA context."""
import argparse
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

from run_large_tileops_scan import source_hash


def command_record(command):
    result = subprocess.run(command, capture_output=True, text=True, timeout=60)
    return {'command': command, 'exit_status': result.returncode,
            'stdout': result.stdout, 'stderr': result.stderr}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--adapter-root', type=Path, required=True)
    parser.add_argument('--tileops-root', type=Path, required=True)
    parser.add_argument('--tilesight-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--gpu', default='1')
    args = parser.parse_args()
    payload = {'schema': 'large-tileops-environment/v1',
               'time_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
               'python': {'executable': sys.executable, 'version': sys.version, 'platform': platform.platform()},
               'packages': sorted((d.metadata['Name'], d.version) for d in importlib.metadata.distributions()),
               'nsys': command_record(['nsys', '--version']),
               'gpu': command_record(['nvidia-smi', '-i', args.gpu,
                    '--query-gpu=uuid,name,driver_version,pci.bus_id,clocks.sm,clocks.mem,memory.total',
                    '--format=csv,noheader,nounits']),
               'environment': {k: os.environ.get(k) for k in ('CUDA_VISIBLE_DEVICES', 'TILELANG_DISABLE_CACHE', 'TILESIGHT_SOURCE_ROOT')},
               'adapter_source_sha256': source_hash(args.adapter_root / 'src'),
               'tools_source_sha256': source_hash(args.adapter_root / 'tools'),
               'tileops_tests_sha256': source_hash(args.tileops_root / 'tests'),
               'tileops_workloads_sha256': source_hash(args.tileops_root / 'workloads'),
               'repositories': {}}
    for name, root in [('adapter', args.adapter_root), ('tileops', args.tileops_root), ('tilesight', args.tilesight_root)]:
        payload['repositories'][name] = {'root': str(root.resolve()),
            'revision': command_record(['git', '-C', str(root), 'rev-parse', 'HEAD']),
            'tracked_status': command_record(['git', '-C', str(root), 'status', '--porcelain', '--untracked-files=no'])}
    args.output.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
