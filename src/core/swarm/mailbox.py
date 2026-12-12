"""Per-Agent Mailbox and Mid-Turn Steering Primitives."""
import logging
import time
from typing import Any, Dict, List, Literal, Optional

logger = logging.getLogger(__name__)

DirectiveType = Literal["steer", "pause", "resume", "cancel"]

class MailboxMessage:
    def __init__(self, sender_id: str, recipient_id: str, directive_type: DirectiveType, payload: Any):
        self.sender_id = sender_id
        self.recipient_id = recipient_id
        self.directive_type = directive_type
        self.payload = payload
        self.timestamp = time.time()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "sender_id": self.sender_id,
            "recipient_id": self.recipient_id,
            "type": self.directive_type,
            "payload": self.payload,
            "timestamp": self.timestamp,
        }

class Mailbox:
    def __init__(self, max_messages_per_context: int = 1000):
        self.inboxes: Dict[str, List[MailboxMessage]] = {}
        self.message_counts: Dict[str, int] = {}
        self.max_messages = max_messages_per_context

    def send(self, recipient_id: str, directive: DirectiveType, payload: Any = None, sender_id: str = "coordinator", context_id: str = "default") -> None:
        total_msgs = self.message_counts.get(context_id, 0)
        if total_msgs >= self.max_messages:
            logger.warning(f"Max swarm messages limit ({self.max_messages}) reached for context '{context_id}'. Message dropped.")
            raise RuntimeError(f"Max swarm messages limit reached for context {context_id}")

        msg = MailboxMessage(sender_id=sender_id, recipient_id=recipient_id, directive_type=directive, payload=payload)
        if recipient_id not in self.inboxes:
            self.inboxes[recipient_id] = []
        self.inboxes[recipient_id].append(msg)
        self.message_counts[context_id] = total_msgs + 1
        logger.info(f"Mailbox sent '{directive}' to '{recipient_id}' from '{sender_id}'")

    def drain(self, agent_id: str) -> List[Dict[str, Any]]:
        if agent_id not in self.inboxes or not self.inboxes[agent_id]:
            return []
        msgs = self.inboxes[agent_id]
        self.inboxes[agent_id] = []
        return [m.to_dict() for m in msgs]

_global_mailbox = Mailbox()
def get_global_mailbox() -> Mailbox:
    return _global_mailbox
