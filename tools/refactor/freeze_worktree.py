"""Snapshot the authorized local worktree into a separate checkout.

Only the destination is written. Git in the source is read-only. Ignored paths
are never traversed. This is a one-time provenance capture, not a migration.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import shutil
import subprocess

DEST = Path(__file__).resolve().parents[2]
SOURCE = DEST.parent / "tilesight-for-tilelang-ir-python"


def git(*args):
    return subprocess.check_output(["git", "-C", str(SOURCE), "-c", "core.quotepath=false", *args])


def sha(data):
    return hashlib.sha256(data).hexdigest()


def canonical(data):
    return data.decode("utf-8").replace("\r\n", "\n").replace("\r", "\n").encode("utf-8")


def paths(*args):
    return [p.decode("utf-8") for p in git(*args).split(b"\0") if p]


def main():
    if SOURCE.resolve() == DEST.resolve():
        raise RuntimeError("source must differ from destination")
    evidence = DEST / "docs/refactor-20260911"
    evidence.mkdir(parents=True, exist_ok=True)
    manifest_path = evidence / "baseline-manifest.json"
    if manifest_path.exists():
        raise RuntimeError("already frozen; use a new checkout")
    before = git("status", "--porcelain=v1", "-z")
    tracked = paths("diff", "--name-only", "-z", "HEAD")
    untracked = paths("ls-files", "--others", "--exclude-standard", "-z")
    adopted, excluded = [], []
    for relative in sorted(set(tracked + untracked)):
        origin = SOURCE / relative
        data = origin.read_bytes()
        record = {"path": relative, "bytes": len(data), "sha256": sha(data),
                  "origin": "tracked_worktree_delta" if relative in tracked else "untracked_worktree_file"}
        if origin.suffix in {".gz", ".zip", ".nsys-rep", ".ncu-rep", ".cubin", ".so", ".dll", ".exe", ".pyc"} or len(data) > 10 * 1024**2:
            excluded.append(dict(record, reason="archive/binary/oversized local evidence; reference and hash only"))
            continue
        if relative.split("/")[0] not in {"src", "tests", "tools", "docs"} or origin.suffix not in {".py", ".json", ".md", ".sh", ".toml", ".txt"}:
            raise RuntimeError(f"unreviewed source file: {relative}")
        target = (DEST / relative).resolve()
        target.relative_to(DEST.resolve())
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(origin, target)
        if sha(target.read_bytes()) != record["sha256"]:
            raise RuntimeError(f"copy changed: {relative}")
        category = ("frozen_experiment_do_not_relocate" if "ncu_gqa_fa3_20260911/" in relative else
                    "review_or_scan_record" if relative.startswith("docs/") else
                    "reviewed_fix_or_regression" if relative.startswith(("src/", "tests/")) or origin.name in {"tileops_checkout.py", "tileops_fixture_source.py"} else
                    "scan_or_experiment_tool")
        adopted.append(dict(record, category=category))
    frozen = []
    selected = paths("ls-files", "-z", "src/*", "tests/*", "tools/*", "examples/*", "pyproject.toml")
    selected += [r["path"] for r in adopted if r["path"].split("/")[0] in {"src", "tests", "tools", "examples"}]
    for relative in sorted(set(selected)):
        data = (SOURCE / relative).read_bytes()
        if canonical(data) != canonical((DEST / relative).read_bytes()):
            raise RuntimeError(f"unfrozen source mismatch: {relative}")
        frozen.append({"path": relative, "bytes": len(data), "source_sha256": sha(data), "canonical_sha256": sha(canonical(data))})
    for record in adopted:
        if sha((SOURCE / record["path"]).read_bytes()) != record["sha256"]:
            raise RuntimeError(f"source changed during capture: {record['path']}")
    if before != git("status", "--porcelain=v1", "-z"):
        raise RuntimeError("source status changed during capture")
    patch = git("diff", "--binary", "HEAD")
    (evidence / "source-worktree.patch").write_bytes(patch)
    manifest = {"schema_version": "tilesight-refactor-baseline/v1", "captured_utc": datetime.now(timezone.utc).isoformat(),
        "source_root": str(SOURCE), "destination_root": str(DEST), "source_head": git("rev-parse", "HEAD").decode().strip(),
        "source_branch": git("branch", "--show-current").decode().strip(), "tracked_delta_count": len(tracked),
        "source_status": before.decode().split("\0"), "adopted": adopted, "excluded": excluded,
        "frozen_source_files": frozen, "source_patch_sha256": sha(patch),
        "reviewed_fixes": ["docs/validation/gqa-typed-copy-code-review-20260910-cn.md", "docs/validation/tileops-post-gqa-entry-compatibility-code-review-20260910-cn.md"],
        "ignored_policy": "No traversal/copy of ignored env, credentials, caches, GPU binaries or live scan directories",
        "inherited_tracked_policy": "Original committed tree inherited via local clone; only listed current deltas overlaid",
        "scope": "Actual local worktree overlay, not old HEAD; no remote/GPU/scan operations"}
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"adopted": len(adopted), "excluded": len(excluded), "frozen_source_files": len(frozen), "manifest": str(manifest_path)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
