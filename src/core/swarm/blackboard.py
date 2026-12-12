"""Scoped Append-Only Blackboard with role-based write scopes and lease tracking."""
import logging
import time
from typing import Any, Dict, List, Optional, Literal

logger = logging.getLogger(__name__)

EntryType = Literal["finding", "artifact_ref", "file_lease", "proposal", "decision"]
RoleType = Literal["worker", "coordinator", "verifier"]

class BlackboardEntry:
    def __init__(
        self,
        entry_id: str,
        entry_type: EntryType,
        author_id: str,
        role: RoleType,
        content: Any,
        timestamp: Optional[float] = None
    ):
        self.entry_id = entry_id
        self.entry_type = entry_type
        self.author_id = author_id
        self.role = role
        self.content = content
        self.timestamp = timestamp or time.time()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "entry_id": self.entry_id,
            "entry_type": self.entry_type,
            "author_id": self.author_id,
            "role": self.role,
            "content": self.content,
            "timestamp": self.timestamp,
        }

class Blackboard:
    def __init__(self, context_id: str = "default"):
        self.context_id = context_id
        self.entries: List[BlackboardEntry] = []
        self.leases: Dict[str, str] = {}  # file_path -> owner_id

    def append(self, entry_type: EntryType, author_id: str, role: RoleType, content: Any, entry_id: Optional[str] = None) -> BlackboardEntry:
        # Enforce role-based write scopes:
        # worker roles may append finding, artifact_ref, file_lease, and proposal.
        # Only coordinator and verifier roles may commit decision entries or revoke leases.
        worker_allowed = {"finding", "artifact_ref", "file_lease", "proposal"}
        coordinator_verifier_allowed = {"finding", "artifact_ref", "file_lease", "proposal", "decision"}

        if role == "worker":
            if entry_type not in worker_allowed:
                msg = f"Unauthorized write attempt: worker '{author_id}' attempted to write restricted entry type '{entry_type}'."
                logger.warning(msg)
                raise PermissionError(msg)
        elif role in ("coordinator", "verifier"):
            if entry_type not in coordinator_verifier_allowed:
                msg = f"Unauthorized write attempt: role '{role}' attempted to write unknown entry type '{entry_type}'."
                logger.warning(msg)
                raise PermissionError(msg)
        else:
            msg = f"Unauthorized write attempt: unknown role '{role}'."
            logger.warning(msg)
            raise PermissionError(msg)

        # Handle file leases if applicable
        if entry_type == "file_lease":
            file_path = content.get("file_path") if isinstance(content, dict) else str(content)
            if file_path in self.leases and self.leases[file_path] != author_id:
                msg = f"File lease conflict: '{file_path}' is already leased by '{self.leases[file_path]}'."
                logger.warning(msg)
                raise ValueError(msg)
            self.leases[file_path] = author_id

        import uuid
        e_id = entry_id or str(uuid.uuid4())
        entry = BlackboardEntry(
            entry_id=e_id,
            entry_type=entry_type,
            author_id=author_id,
            role=role,
            content=content
        )
        self.entries.append(entry)
        logger.info(f"Blackboard[{self.context_id}] appended {entry_type} by {author_id} ({role})")
        return entry

    def revoke_lease(self, file_path: str, author_id: str, role: RoleType) -> bool:
        if role not in ("coordinator", "verifier"):
            msg = f"Unauthorized lease revocation: role '{role}' ('{author_id}') cannot revoke leases."
            logger.warning(msg)
            raise PermissionError(msg)
        if file_path in self.leases:
            owner = self.leases.pop(file_path)
            self.append(
                entry_type="proposal",
                author_id=author_id,
                role=role,
                content={"action": "revoke_lease", "file_path": file_path, "previous_owner": owner}
            )
            logger.info(f"Lease revoked for '{file_path}' by {author_id} ({role})")
            return True
        return False

    def release_leases_by_owner(self, owner_id: str):
        paths_to_release = [p for p, owner in self.leases.items() if owner == owner_id]
        for p in paths_to_release:
            self.leases.pop(p, None)
            logger.info(f"Released lease for '{p}' held by cancelled agent {owner_id}")

    def get_entries(self, entry_type: Optional[EntryType] = None) -> List[BlackboardEntry]:
        if entry_type:
            return [e for e in self.entries if e.entry_type == entry_type]
        return list(self.entries)

    def query(self, filters: Dict[str, Any]) -> List[BlackboardEntry]:
        results = self.entries
        for k, v in filters.items():
            results = [e for e in results if getattr(e, k, None) == v]
        return results

_global_blackboards: Dict[str, Blackboard] = {}

def get_global_blackboard(context_id: str = "default") -> Blackboard:
    if context_id not in _global_blackboards:
        _global_blackboards[context_id] = Blackboard(context_id=context_id)
    return _global_blackboards[context_id]
