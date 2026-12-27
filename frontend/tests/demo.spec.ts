import { expect, test } from "@playwright/test";
import { createAccount, password } from "./helpers";

test("registration, persistent session, account settings, logout and login", async ({
  page,
}) => {
  const email = "ui-" + crypto.randomUUID() + "@example.test";
  await page.goto("/register/");
  await page.getByLabel("Email", { exact: true }).fill(email);
  await page.getByLabel("Password", { exact: true }).fill(password);
  await page.getByLabel("Confirm password", { exact: true }).fill(password);
  await page
    .getByRole("button", { name: "Create account", exact: true })
    .click();
  await expect(page).toHaveURL(/\/studio\//);
  await page.reload();
  await expect(
    page.getByRole("heading", { name: "Overview", exact: true }),
  ).toBeVisible();
  await page.getByRole("link", { name: "Account settings" }).click();
  await expect(page.getByText(email, { exact: true })).toBeVisible();
  await page.getByRole("button", { name: "Sign out", exact: true }).click();
  await expect(page).toHaveURL(/\/login\//);
  await page.goto("/studio/");
  await expect(page).toHaveURL(/\/login\//);
  await page.getByLabel("Email", { exact: true }).fill(email);
  await page.getByLabel("Password", { exact: true }).fill(password);
  await page.getByRole("button", { name: "Sign in", exact: true }).click();
  await expect(
    page.getByRole("heading", { name: "Overview", exact: true }),
  ).toBeVisible();
});

test("separate browser accounts cannot read each other’s models or runs", async ({
  browser,
}, info) => {
  test.skip(info.project.name !== "desktop");
  const first = await browser.newContext({
    baseURL: process.env.TASKMINT_URL ?? "http://127.0.0.1:8740",
  });
  const second = await browser.newContext({
    baseURL: process.env.TASKMINT_URL ?? "http://127.0.0.1:8740",
  });
  try {
    const owner = await createAccount(first, "owner");
    await createAccount(second, "other");
    const pair = await (
      await first.request.post("/api/v1/samples/regression", {
        headers: { "X-CSRF-Token": owner.csrfToken },
      })
    ).json();
    const run = await (
      await first.request.post("/api/v1/runs", {
        headers: { "X-CSRF-Token": owner.csrfToken },
        data: { model: pair.model.id, dataset: pair.dataset.id, metric: "mae" },
      })
    ).json();
    expect(
      await (await second.request.get("/api/v1/artifacts")).json(),
    ).toEqual([]);
    expect(await (await second.request.get("/api/v1/runs")).json()).toEqual([]);
    expect((await second.request.get("/api/v1/runs/" + run.id)).status()).toBe(
      404,
    );
    const page = await second.newPage();
    await page.goto("/studio/");
    await expect(
      page.getByText(
        "Your runs will appear here after you start an experiment.",
      ),
    ).toBeVisible();
  } finally {
    await first.close();
    await second.close();
  }
});
