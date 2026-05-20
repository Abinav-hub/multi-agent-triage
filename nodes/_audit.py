"""Shared audit-entry helper used by all node files."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime

from schemas import AuditEntry


def make_audit_entry(
    step: int,
    agent: str,
    in_data: dict,
    out_data: dict,
    warnings: list[str] | None = None,
) -> AuditEntry:
    def _h(d: dict) -> str:
        raw = json.dumps(d, default=str, sort_keys=True).encode()
        return "sha256:" + hashlib.sha256(raw).hexdigest()[:16]

    return AuditEntry(
        step=step,
        agent=agent,
        input_hash=_h(in_data),
        output_hash=_h(out_data),
        timestamp_utc=datetime.utcnow(),
        status="success",
        warnings=warnings or [],
    )
