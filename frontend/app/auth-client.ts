export type User = { id: string; email: string; created: string };
export type Session = {
  user: User | null;
  csrfToken: string | null;
  expiresAt: number | null;
};

let csrfToken: string | null = null;
let sessionPromise: Promise<Session> | null = null;

export function rememberSession(session: Session) {
  csrfToken = session.csrfToken;
  sessionPromise = Promise.resolve(session);
  window.dispatchEvent(
    new CustomEvent("taskmint-session", { detail: session }),
  );
  return session;
}
export function getSession(force = false): Promise<Session> {
  if (force) sessionPromise = null;
  if (!sessionPromise) {
    sessionPromise = fetch("/api/v1/auth/session", {
      cache: "no-store",
      credentials: "same-origin",
    })
      .then(async (response) => {
        if (!response.ok)
          throw new Error("Could not check your session. Reload to try again.");
        const session: Session = await response.json();
        csrfToken = session.csrfToken;
        return session;
      })
      .catch((error) => {
        sessionPromise = null;
        throw error;
      });
  }
  return sessionPromise;
}
export async function csrfHeader(): Promise<Record<string, string>> {
  if (!csrfToken) await getSession(true);
  return csrfToken ? { "X-CSRF-Token": csrfToken } : {};
}
export function clearSession() {
  csrfToken = null;
  sessionPromise = null;
}
export function safeNext(value: string | null) {
  return value && /^\/(studio|account)\/(?:[?#].*)?$/.test(value)
    ? value
    : "/studio/";
}
