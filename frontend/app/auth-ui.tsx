"use client";

import { useEffect, useState } from "react";
import { ArrowRight, Eye, EyeOff } from "lucide-react";
import { Brand } from "./brand";
import { post } from "./api";
import {
  getSession,
  rememberSession,
  safeNext,
  type Session,
} from "./auth-client";

export function StartLink({
  children,
  className = "",
  intent = "register",
}: {
  children: React.ReactNode;
  className?: string;
  intent?: "register" | "login" | "studio";
}) {
  const [signedIn, setSignedIn] = useState(false);
  useEffect(() => {
    let alive = true;
    void getSession()
      .then((session) => {
        if (alive) setSignedIn(!!session.user);
      })
      .catch(() => {});
    return () => {
      alive = false;
    };
  }, []);
  const href = signedIn
    ? "/studio/"
    : intent === "studio"
      ? "/login/"
      : intent === "login"
        ? "/login/"
        : "/register/";
  return (
    <a className={className} href={href}>
      {signedIn && intent === "login" ? "Studio" : children}
    </a>
  );
}

export default function AuthForm({ mode }: { mode: "login" | "register" }) {
  const registration = mode === "register";
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [confirm, setConfirm] = useState("");
  const [show, setShow] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  useEffect(() => {
    void getSession()
      .then((session) => {
        if (session.user)
          location.replace(
            safeNext(new URLSearchParams(location.search).get("next")),
          );
      })
      .catch((error) => setError(error.message));
  }, []);
  async function submit(event: React.FormEvent) {
    event.preventDefault();
    setError("");
    if (registration && password !== confirm) {
      setError("Passwords must match.");
      return;
    }
    setBusy(true);
    try {
      const session = await post<Session>("/auth/" + mode, {
        email: email.trim(),
        password,
        ...(registration ? { confirm_password: confirm } : {}),
      });
      rememberSession(session);
      location.assign(
        safeNext(new URLSearchParams(location.search).get("next")),
      );
    } catch (error) {
      setError((error as Error).message);
      setBusy(false);
    }
  }
  return (
    <div className="auth-page">
      <header className="auth-header">
        <Brand />
        <a href={registration ? "/login/" : "/register/"}>
          {registration
            ? "Already have an account? Sign in"
            : "Create an account"}{" "}
          <ArrowRight size={14} />
        </a>
      </header>
      <main id="main" className="auth-main">
        <div className="auth-symbol" aria-hidden="true">
          <span />
          <span />
          <span />
        </div>
        <h1>
          {registration ? "Your next discovery starts here." : "Welcome back."}
        </h1>
        <p>
          {registration
            ? "Create your TaskMint account."
            : "Sign in to your research workspace."}
        </p>
        <form className="stack auth-form" onSubmit={submit}>
          <label className="field">
            Email
            <input
              type="email"
              autoComplete="email"
              required
              maxLength={254}
              autoCapitalize="none"
              value={email}
              onChange={(event) => setEmail(event.target.value)}
              disabled={busy}
            />
          </label>
          <label className="field">
            Password
            <span className="password-input">
              <input
                type={show ? "text" : "password"}
                autoComplete={
                  registration ? "new-password" : "current-password"
                }
                required
                minLength={12}
                maxLength={128}
                value={password}
                onChange={(event) => setPassword(event.target.value)}
                disabled={busy}
                aria-describedby={registration ? "password-help" : undefined}
              />
              <button
                type="button"
                aria-label={show ? "Hide password" : "Show password"}
                aria-pressed={show}
                onClick={() => setShow(!show)}
              >
                {show ? <EyeOff size={17} /> : <Eye size={17} />}
              </button>
            </span>
          </label>
          {registration && (
            <>
              <p className="field-help" id="password-help">
                Use at least 12 characters.
              </p>
              <label className="field">
                Confirm password
                <input
                  type={show ? "text" : "password"}
                  autoComplete="new-password"
                  required
                  minLength={12}
                  maxLength={128}
                  value={confirm}
                  onChange={(event) => setConfirm(event.target.value)}
                  disabled={busy}
                />
              </label>
            </>
          )}
          {error && (
            <p className="error auth-error" role="alert">
              {error}
            </p>
          )}
          <button className="button primary" disabled={busy}>
            {busy
              ? registration
                ? "Creating account…"
                : "Signing in…"
              : registration
                ? "Create account"
                : "Sign in"}
            <ArrowRight size={16} />
          </button>
        </form>
        <p className="auth-note">
          {registration
            ? "Your account and experiments are stored on this server. Existing unassigned data requires an explicit local administrator assignment."
            : "Sessions last up to seven days. You can sign out at any time."}
        </p>
        <a className="auth-back" href="/">
          Back to TaskMint
        </a>
      </main>
      <footer className="auth-footer">
        <span>TaskMint</span>
        <a href="/guide/">Documentation</a>
      </footer>
    </div>
  );
}
