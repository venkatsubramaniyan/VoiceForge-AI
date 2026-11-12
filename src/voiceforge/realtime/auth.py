from __future__ import annotations

import hashlib
import hmac
import secrets
import time
import uuid
from dataclasses import dataclass, field

from .config import RealtimeSettings


class AuthorizationError(Exception):
    pass


class SessionBusyError(AuthorizationError):
    pass


@dataclass
class VoiceSession:
    session_id: str
    owner: str
    created_at: float
    expires_at: float
    resume_hash: bytes
    transcript: list[dict[str, str]] = field(default_factory=list)
    interrupted_response: dict[str, str] | None = None
    active_turn: str | None = None
    connected: bool = False


class SessionAuthority:
    """Single-process session store and rotating, one-use connection tickets."""

    def __init__(self, settings: RealtimeSettings, signing_key: bytes | None = None) -> None:
        self.settings = settings
        self._key = signing_key or secrets.token_bytes(32)
        self._sessions: dict[str, VoiceSession] = {}
        self._tickets: dict[bytes, tuple[str, float]] = {}

    @staticmethod
    def _digest(value: str) -> bytes:
        return hashlib.sha256(value.encode("utf-8")).digest()

    def _sign(self, body: str) -> str:
        return hmac.new(self._key, body.encode("ascii"), hashlib.sha256).hexdigest()

    def _ticket(self, session_id: str) -> str:
        nonce = secrets.token_urlsafe(32)
        expiry = int(time.time()) + self.settings.token_lifetime_seconds
        body = f"{self.settings.issuer}|{self.settings.audience}|{session_id}|{expiry}|{nonce}"
        token = f"{body}|{self._sign(body)}"
        self._tickets[self._digest(token)] = (session_id, expiry)
        return token

    def _remove_session(self, session_id: str) -> None:
        self._sessions.pop(session_id, None)
        for token_hash, ticket in list(self._tickets.items()):
            if ticket[0] == session_id:
                del self._tickets[token_hash]

    def create(self, owner: str = "local-development-user") -> tuple[VoiceSession, str, str]:
        now = time.time()
        for session_id, session in list(self._sessions.items()):
            if session.expires_at <= now:
                self._remove_session(session_id)
        if len(self._sessions) >= self.settings.max_sessions:
            raise AuthorizationError("Maximum concurrent sessions reached")
        session_id = uuid.uuid4().hex
        resume = secrets.token_urlsafe(32)
        session = VoiceSession(
            session_id, owner, now,
            now + self.settings.session_lifetime_seconds,
            self._digest(resume),
        )
        self._sessions[session_id] = session
        return session, self._ticket(session_id), resume

    def resume(self, session_id: str, resume_token: str, owner: str = "local-development-user") -> tuple[str, str]:
        session = self.get_owned(session_id, owner)
        if session.connected:
            raise SessionBusyError("Session still has an active connection")
        supplied = self._digest(resume_token)
        if not hmac.compare_digest(session.resume_hash, supplied):
            raise AuthorizationError("Session resume is not authorized")
        next_resume = secrets.token_urlsafe(32)
        session.resume_hash = self._digest(next_resume)
        return self._ticket(session_id), next_resume

    def consume(self, session_id: str, token: str, owner: str = "local-development-user") -> VoiceSession:
        session = self.get_owned(session_id, owner)
        digest = self._digest(token)
        record = self._tickets.pop(digest, None)
        if record is None or record[0] != session_id or record[1] < time.time():
            raise AuthorizationError("Connection ticket is invalid, expired or already used")
        parts = token.split("|")
        if len(parts) != 6:
            raise AuthorizationError("Connection ticket is malformed")
        issuer, audience, sid, expires, nonce, signature = parts
        body = "|".join(parts[:-1])
        try:
            expired = int(expires) < int(time.time())
        except ValueError:
            raise AuthorizationError("Connection ticket claims are invalid") from None
        if (issuer != self.settings.issuer or audience != self.settings.audience
                or sid != session_id or not nonce or expired
                or not hmac.compare_digest(signature, self._sign(body))):
            raise AuthorizationError("Connection ticket claims are invalid")
        return session

    def get_owned(self, session_id: str, owner: str = "local-development-user") -> VoiceSession:
        session = self._sessions.get(session_id)
        if session is None or session.expires_at <= time.time() or not hmac.compare_digest(
            session.owner.encode(), owner.encode()
        ):
            raise AuthorizationError("Session is unavailable or not owned by this identity")
        return session

    def close(self, session_id: str, owner: str = "local-development-user") -> None:
        self.get_owned(session_id, owner)
        self._remove_session(session_id)

    def get(self, session_id: str) -> VoiceSession:
        return self.get_owned(session_id)
