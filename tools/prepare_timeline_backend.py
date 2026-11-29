"""Create an isolated, reproducible TileSight integration checkout.

The supplied base checkout is never edited. Run with --base CHECKOUT --output NEW_PATH.
"""
import argparse
import os
from pathlib import Path
import subprocess

BASE = '75428c41b7a1127497151a3db4316a1223d342cf'


def prepare(base, output):
    base, output = Path(base).resolve(), Path(output).resolve()
    if output.exists():
        raise ValueError('output must not exist')
    patch = Path(__file__).resolve().parents[1] / 'integrations/tilesight/event-timeline-provider.patch'
    def git(root, *args, **kwargs):
        return subprocess.run(['git', '-C', str(root), *args], check=True,
                              capture_output=True, text=True, **kwargs).stdout.strip()
    if git(base, 'rev-parse', 'HEAD') != BASE or git(base, 'status', '--porcelain'):
        raise ValueError('base must be the clean pinned TileSight checkout')
    git(base, 'worktree', 'add', '--detach', str(output), BASE)
    patch_text = patch.read_text(encoding='utf-8')
    git(output, 'apply', '--check', '-', input=patch_text)
    git(output, 'apply', '-', input=patch_text)
    git(output, 'add', 'tilesight/modeling/native_executor.py', 'tilesight/modeling/program/analysis.py')
    tree = git(output, 'write-tree')
    env = dict(os.environ, GIT_AUTHOR_NAME='TileSight frontend integration',
               GIT_AUTHOR_EMAIL='integration@localhost', GIT_COMMITTER_NAME='TileSight frontend integration',
               GIT_COMMITTER_EMAIL='integration@localhost', GIT_AUTHOR_DATE='2026-11-23T00:00:00+0000',
               GIT_COMMITTER_DATE='2026-11-23T00:00:00+0000')
    revision = git(output, 'commit-tree', tree, '-p', BASE,
                   '-m', 'Add explicit post-cost region and resident scheduling provider v2', env=env)
    git(output, 'reset', '--soft', revision)
    print(revision)
    print('TILESIGHT_EVENT_SOURCE_ROOT=' + str(output))
    return revision


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    prepare(args.base, args.output)
