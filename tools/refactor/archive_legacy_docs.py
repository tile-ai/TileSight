"""One-time, non-overwriting archival of replaced pre-refactor user guides."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = ROOT / "docs/archive/pre-refactor-20260911"
REPLACED = {
    "README.md": "project-README.md",
    "docs/README.md": "docs-README.md",
    "docs/cli-user-guide-cn.md": "cli-user-guide-cn.md",
    "docs/architecture-workflow-cn.md": "architecture-workflow-cn.md",
    "docs/support-status-cn.md": "support-status-cn.md",
    "docs/roadmap-cn.md": "roadmap-cn.md",
    "docs/runtime-observation-contract-cn.md": "runtime-observation-contract-cn.md",
}


def main():
    if ARCHIVE.exists():
        raise FileExistsError("archive already exists; refusing to replace historical documents")
    ARCHIVE.mkdir(parents=True)
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    rows = []
    for relative, name in REPLACED.items():
        source = ROOT / relative
        body = source.read_bytes()
        target = ARCHIVE / name
        target.write_bytes(body)
        rows.append({"original": relative, "archive": target.relative_to(ROOT).as_posix(), "source_sha256": hashlib.sha256(body).hexdigest(), "action": "archived_before_rewrite"})
    index = ROOT / "docs/refactor-20260911/document-disposition.json"
    if index.exists():
        raise FileExistsError("document disposition already exists")
    index.write_text(json.dumps({"schema_version": "refactor-document-disposition/v1", "source_commit": revision, "documents": rows, "fixed_historical_collections": ["docs/manifests", "docs/validation", "experiments", "tools/ncu_gqa_fa3_20260911"], "policy": "Machine-referenced evidence retains its existing path and bytes; current guides are indexed separately."}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
