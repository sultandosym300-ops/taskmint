"use client";

import { useEffect, useState } from "react";
import { ArrowLeft, LogOut } from "lucide-react";
import { Brand } from "../brand";
import { post } from "../api";
import {
  clearSession,
  getSession,
  rememberSession,
  type Session,
} from "../auth-client";

export default function Account() {
  const [session, setSession] = useState<Session>();
  const [current, setCurrent] = useState("");
  const [password, setPassword] = useState("");
  const [confirm, setConfirm] = useState("");
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState("");
  const [error, setError] = useState("");
  useEffect(() => {
    void getSession(true)
      .then((result) => {
        if (!result.user) location.replace("/login/?next=/account/");
        else setSession(result);
      })
      .catch((error) => setError(error.message));
  }, []);
  async function change(event: React.FormEvent) {
    event.preventDefault();
    setBusy(true);
    setError("");
    setMessage("");
    if (password !== confirm) {
      setError("Passwords must match.");
      setBusy(false);
      return;
    }
    try {
      const result = await post<Session>("/auth/password", {
        current_password: current,
        password,
        confirm_password: confirm,
      });
      setSession(rememberSession(result));
      setCurrent("");
      setPassword("");
      setConfirm("");
      setMessage("Password updated. Other sessions have been signed out.");
    } catch (error) {
      setError((error as Error).message);
    } finally {
      setBusy(false);
    }
  }
  async function logout() {
    setBusy(true);
    setError("");
    try {
      await post("/auth/logout");
      clearSession();
      location.assign("/login/");
    } catch (error) {
      setError((error as Error).message);
      setBusy(false);
    }
  }
  return (
    <div className="account-page">
      <header className="auth-header">
        <Brand />
        <a href="/studio/">
          <ArrowLeft size={14} /> Back to Studio
        </a>
      </header>
      <main id="main" className="account-main stack">
        <h1>Your account.</h1>
        <section className="account-summary">
          <span>Email</span>
          <strong>{session?.user?.email ?? "Loading account…"}</strong>
          <p>Your account is local to this server.</p>
        </section>
        <form className="stack" onSubmit={change}>
          <h2>Change password</h2>
          <label className="field">
            Current password
            <input
              required
              type="password"
              autoComplete="current-password"
              maxLength={128}
              value={current}
              onChange={(e) => setCurrent(e.target.value)}
              disabled={busy}
            />
          </label>
          <label className="field">
            New password
            <input
              required
              type="password"
              autoComplete="new-password"
              minLength={12}
              maxLength={128}
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              disabled={busy}
            />
          </label>
          <label className="field">
            Confirm new password
            <input
              required
              type="password"
              autoComplete="new-password"
              minLength={12}
              maxLength={128}
              value={confirm}
              onChange={(e) => setConfirm(e.target.value)}
              disabled={busy}
            />
          </label>
          {error && (
            <p className="error" role="alert">
              {error}
            </p>
          )}
          {message && (
            <p className="success" role="status">
              {message}
            </p>
          )}
          <div>
            <button
              className="button primary"
              disabled={busy || !session?.user}
            >
              Update password
            </button>
          </div>
        </form>
        <section className="account-sessions">
          <h2>Session</h2>
          <p>Signing out revokes this browser’s session immediately.</p>
          <button
            className="button secondary"
            onClick={logout}
            disabled={busy || !session?.user}
          >
            <LogOut size={15} /> Sign out
          </button>
        </section>
      </main>
    </div>
  );
}
