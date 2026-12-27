import { expect, type BrowserContext } from "@playwright/test";
export const password = "taskmint-browser-passphrase-2026";
export async function createAccount(
  context: BrowserContext,
  prefix = "research",
) {
  const email = prefix + "-" + crypto.randomUUID() + "@example.test";
  const response = await context.request.post("/api/v1/auth/register", {
    data: { email, password, confirm_password: password },
  });
  expect(response.status(), await response.text()).toBe(201);
  return { email, ...(await response.json()) };
}
