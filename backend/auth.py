"""Argon2id accounts, revocable opaque sessions and database-backed login limits."""
import hashlib
import secrets
import sqlite3
from time import time
from uuid import uuid4

from argon2 import PasswordHasher
from argon2.exceptions import VerificationError
from fastapi import HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from backend.store import now

COOKIE = "taskmint_session"
LIFETIME = 7 * 24 * 60 * 60
passwords = PasswordHasher(time_cost=3, memory_cost=65536, parallelism=2)
DUMMY = passwords.hash(secrets.token_urlsafe(24))


class SessionUser(BaseModel):
    id: str
    email: str
    created: str


class SessionInfo(BaseModel):
    user: SessionUser | None
    csrfToken: str | None
    expiresAt: float | None


class SignedOut(BaseModel):
    signedOut: bool


class Credentials(BaseModel):
    model_config = ConfigDict(extra="forbid")
    email: str = Field(min_length=3, max_length=254, pattern=r"^[^\s@]+@[^\s@]+\.[^\s@]+$")
    password: str = Field(min_length=12, max_length=128, repr=False)


class Registration(Credentials):
    confirm_password: str = Field(min_length=12, max_length=128, repr=False)


class PasswordChange(BaseModel):
    model_config = ConfigDict(extra="forbid")
    current_password: str = Field(min_length=1, max_length=128, repr=False)
    password: str = Field(min_length=12, max_length=128, repr=False)
    confirm_password: str = Field(min_length=12, max_length=128, repr=False)


def digest(token):
    return hashlib.sha256(token.encode()).hexdigest()


class Auth:
    def __init__(self, store, secure=False):
        self.store = store
        self.secure = secure

    def throttle(self, request, category):
        client = request.client.host if request.client else "local"
        key = digest(category + ":" + client)
        moment = time()
        limit = 12 if category == "login" else 24
        with self.store.conn() as db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("DELETE FROM auth_attempts WHERE at < ?", (moment - 900,))
            count = db.execute("SELECT COUNT(*) FROM auth_attempts WHERE key=?", (key,)).fetchone()[0]
            if count >= limit:
                raise HTTPException(429, "Too many attempts. Try again in 15 minutes.", headers={"Retry-After": "900"})
            db.execute("INSERT INTO auth_attempts VALUES (?,?)", (key, moment))

    def session(self, request):
        token = request.cookies.get(COOKIE)
        if not token or len(token) > 160:
            return None
        with self.store.conn() as db:
            row = db.execute("""SELECT s.hash,s.csrf,s.expires,u.id,u.email,u.created
                FROM sessions s JOIN users u ON u.id=s.user WHERE s.hash=? AND s.expires>?""",
                             (digest(token), time())).fetchone()
        return dict(row) if row else None

    def issue(self, db, user, response):
        # The caller holds the credential-change transaction through session creation.
        token, csrf = secrets.token_urlsafe(36), secrets.token_urlsafe(32)
        moment = time()
        db.execute("DELETE FROM sessions WHERE expires < ?", (moment,))
        db.execute("INSERT INTO sessions VALUES (?,?,?,?,?)",
                   (digest(token), user["id"], csrf, moment + LIFETIME, moment))
        response.set_cookie(COOKIE, token, max_age=LIFETIME, httponly=True,
                            secure=self.secure, samesite="lax", path="/")
        return {"user": {"id": user["id"], "email": user["email"], "created": user["created"]},
                "csrfToken": csrf, "expiresAt": moment + LIFETIME}

    def register(self, body, response, request):
        self.throttle(request, "register")
        if body.password != body.confirm_password:
            raise HTTPException(422, "Passwords must match.")
        hashed = passwords.hash(body.password)
        user = {"id": uuid4().hex, "email": body.email.strip().lower(), "created": now()}
        try:
            with self.store.conn() as db:
                db.execute("BEGIN IMMEDIATE")
                db.execute("INSERT INTO users VALUES (?,?,?,?)",
                           (user["id"], user["email"], hashed, user["created"]))
                return self.issue(db, user, response)
        except sqlite3.IntegrityError as exc:
            raise HTTPException(409, "An account with this email already exists. Sign in instead.") from exc

    def login(self, body, response, request):
        self.throttle(request, "login")
        with self.store.conn() as db:
            row = db.execute("SELECT * FROM users WHERE email=?", (body.email.strip().lower(),)).fetchone()
        try:
            passwords.verify(row["password"] if row else DUMMY, body.password)
        except VerificationError:
            raise HTTPException(401, "Email or password is incorrect.")
        if row is None:
            raise HTTPException(401, "Email or password is incorrect.")
        replacement = passwords.hash(body.password) if passwords.check_needs_rehash(row["password"]) else None
        with self.store.conn() as db:
            db.execute("BEGIN IMMEDIATE")
            current = db.execute("SELECT password FROM users WHERE id=?", (row["id"],)).fetchone()
            if current is None or not secrets.compare_digest(current["password"], row["password"]):
                raise HTTPException(401, "Email or password is incorrect.")
            if replacement:
                db.execute("UPDATE users SET password=? WHERE id=?", (replacement, row["id"]))
            if old := request.cookies.get(COOKIE):
                db.execute("DELETE FROM sessions WHERE hash=?", (digest(old),))
            return self.issue(db, dict(row), response)

    def logout(self, session, response):
        with self.store.conn() as db:
            db.execute("DELETE FROM sessions WHERE hash=?", (session["hash"],))
        response.delete_cookie(COOKIE, httponly=True, secure=self.secure, samesite="lax", path="/")
        return {"signedOut": True}

    def change_password(self, body, session, response, request):
        self.throttle(request, "password")
        if body.password != body.confirm_password:
            raise HTTPException(422, "Passwords must match.")
        with self.store.conn() as db:
            row = db.execute("SELECT password FROM users WHERE id=?", (session["id"],)).fetchone()
        try:
            passwords.verify(row["password"], body.current_password)
        except VerificationError:
            raise HTTPException(422, "Current password is incorrect.")
        hashed = passwords.hash(body.password)
        with self.store.conn() as db:
            db.execute("BEGIN IMMEDIATE")
            changed = db.execute("UPDATE users SET password=? WHERE id=? AND password=?",
                                 (hashed, session["id"], row["password"])).rowcount
            if not changed:
                raise HTTPException(409, "Your password changed in another session. Sign in again.")
            db.execute("DELETE FROM sessions WHERE user=?", (session["id"],))
            return self.issue(db, session, response)
