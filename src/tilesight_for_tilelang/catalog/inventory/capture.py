"""One-shot construction of deterministic inventory capture payloads."""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from re import fullmatch

from ..types import CATALOG_SCHEMA_VERSION
from .codec import create_inventory_capture_envelope
from .registry import InventoryContext, InventoryScannerRegistry
from .types import (
    INVENTORY_SCHEMA_VERSION,
    CaptureMode,
    DisplayLocation,
    InventoryCaptureEnvelope,
    InventoryCapturePayload,
    SourceRevision,
)


@dataclass(frozen=True)
class WorktreeIdentity:
    """Immutable result of the one allowed adapter worktree inspection."""

    head_revision: str
    diff_digest: str | None

    def __post_init__(self) -> None:
        if (
            type(self.head_revision) is not str
            or not self.head_revision
            or self.head_revision.strip() != self.head_revision
        ):
            raise ValueError("WorktreeIdentity.head_revision must be normalized text")
        if (
            self.diff_digest is not None
            and fullmatch(r"sha256:[0-9a-f]{64}", self.diff_digest) is None
        ):
            raise ValueError("WorktreeIdentity.diff_digest must be a SHA-256 digest")


def git_worktree_identity(repository_root: Path) -> WorktreeIdentity:
    """Return HEAD and a stable dirty-tree digest including untracked files."""

    root = repository_root.resolve()
    try:
        head = (
            subprocess.run(
                ("git", "-C", str(root), "rev-parse", "HEAD"),
                check=True,
                capture_output=True,
                text=True,
                timeout=10,
            )
            .stdout.strip()
            .lower()
        )
        tracked = subprocess.run(
            ("git", "-C", str(root), "diff", "HEAD", "--binary", "--no-ext-diff"),
            check=True,
            capture_output=True,
            timeout=30,
        ).stdout
        untracked_raw = subprocess.run(
            (
                "git",
                "-C",
                str(root),
                "ls-files",
                "--others",
                "--exclude-standard",
                "-z",
            ),
            check=True,
            capture_output=True,
            timeout=10,
        ).stdout
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
        raise ValueError("cannot establish adapter git worktree identity") from error
    digest = sha256()
    digest.update(b"tracked\0")
    digest.update(tracked)
    untracked = tuple(sorted(item for item in untracked_raw.split(b"\0") if item))
    for relative_bytes in untracked:
        try:
            relative = relative_bytes.decode("utf-8")
        except UnicodeDecodeError as error:
            raise ValueError("untracked path is not valid UTF-8") from error
        source = (root / relative).resolve()
        try:
            source.relative_to(root)
        except ValueError as error:
            raise ValueError("untracked path escapes repository root") from error
        digest.update(b"untracked\0")
        digest.update(relative.replace("\\", "/").encode("utf-8"))
        digest.update(b"\0")
        digest.update(source.read_bytes())
    dirty = bool(tracked or untracked)
    return WorktreeIdentity(head, f"sha256:{digest.hexdigest()}" if dirty else None)


def capture_inventory(
    context: InventoryContext,
    scanner_registry: InventoryScannerRegistry,
    *,
    capture_mode: CaptureMode,
    source_revisions: tuple[SourceRevision, ...],
    worktree_identity: WorktreeIdentity,
    captured_at_utc: str,
    host_summary: str | None = None,
    display_locations: tuple[DisplayLocation, ...] = (),
) -> InventoryCaptureEnvelope:
    """Run each registered scanner exactly once and freeze its shared result.

    Reconciliation, manifest generation, diffing, and documentation must reuse
    this envelope instead of independently rescanning the repositories.
    """

    if type(context) is not InventoryContext:
        raise TypeError("context must be exactly InventoryContext")
    if type(scanner_registry) is not InventoryScannerRegistry:
        raise TypeError("scanner_registry must be exactly InventoryScannerRegistry")
    if type(worktree_identity) is not WorktreeIdentity:
        raise TypeError("worktree_identity must be exactly WorktreeIdentity")
    if context.adapter_revision != worktree_identity.head_revision:
        raise ValueError("InventoryContext adapter revision does not match git HEAD")
    if (
        capture_mode is CaptureMode.PUBLISHED
        and worktree_identity.diff_digest is not None
    ):
        raise ValueError("published capture requires a clean adapter worktree")
    results = scanner_registry.scan_all(context)
    payload = InventoryCapturePayload(
        INVENTORY_SCHEMA_VERSION,
        capture_mode,
        context.adapter_revision,
        worktree_identity.diff_digest,
        CATALOG_SCHEMA_VERSION,
        f"sha256:{context.catalog_registry.snapshot_digest}",
        context.profile_id,
        source_revisions,
        tuple(sorted((item.run for item in results), key=lambda item: item.identity)),
        tuple(
            sorted(
                (observation for item in results for observation in item.observations),
                key=lambda item: item.identity,
            )
        ),
    )
    return create_inventory_capture_envelope(
        payload,
        captured_at_utc=captured_at_utc,
        host_summary=host_summary,
        display_locations=display_locations,
    )


__all__ = ["WorktreeIdentity", "capture_inventory", "git_worktree_identity"]
