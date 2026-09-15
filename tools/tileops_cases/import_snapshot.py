"""Copy one upstream source tree from git without changing its bytes."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import subprocess
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SCOPE = ('src/tileops', 'LICENSE', 'pyproject.toml')


def import_snapshot(checkout: Path, revision: str, destination: Path = ROOT) -> dict:
    resolved = subprocess.check_output(
        ['git', '-C', str(checkout), 'rev-parse', revision + '^{commit}'], text=True).strip()
    if resolved != revision:
        raise ValueError('snapshot requires a full commit SHA')
    source_root = destination / 'sources'
    if source_root.exists():
        raise FileExistsError(f'will not overwrite a source snapshot: {source_root}')
    archive = subprocess.check_output(
        ['git', '-C', str(checkout), 'archive', '--format=tar', revision, *SCOPE])
    files = {}
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        for member in tar:
            if member.isdir():
                continue
            if not member.isfile():
                raise ValueError(f'unsupported archive member: {member.name}')
            target = (source_root / member.name).resolve()
            if source_root.resolve() not in target.parents:
                raise ValueError('archive path escaped source root')
            data = tar.extractfile(member).read()
            files[member.name] = hashlib.sha256(data).hexdigest()
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
    metadata = {
        'schema_version': 'tileops-source-snapshot/v1',
        'id': 'tileops-' + revision[:8],
        'upstream': 'https://github.com/tile-ai/TileOPs.git',
        'commit': revision, 'source_root': 'sources', 'scope': list(SCOPE),
        'license': {'spdx': 'MIT', 'path': 'LICENSE', 'copyright': 'Tile-AI'},
        'files': dict(sorted(files.items())),
    }
    (destination / 'snapshot.json').write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    return metadata


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkout', required=True, type=Path)
    parser.add_argument('--revision', required=True)
    args = parser.parse_args()
    result = import_snapshot(args.checkout, args.revision)
    print(json.dumps({'snapshot': result['id'], 'files': len(result['files'])}))
