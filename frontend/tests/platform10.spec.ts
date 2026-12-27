import { expect, test } from "@playwright/test";
import { createAccount } from "./helpers";

test("create AI validates a plan, trains locally and exports independent inference", async ({
  page,
  context,
}) => {
  await createAccount(context, "create10");
  await page.goto("/studio/#creation");
  await page
    .getByRole("button", { name: "Build training plan", exact: true })
    .click();
  await expect(
    page.getByRole("heading", { name: "Your executable plan" }),
  ).toBeVisible();
  await expect(
    page.getByRole("button", { name: "Create and train AI", exact: true }),
  ).toBeEnabled();
  await page
    .getByRole("button", { name: "Create and train AI", exact: true })
    .click();
  await expect(
    page.getByRole("link", { name: "Download AI bundle", exact: true }),
  ).toBeVisible({ timeout: 90000 });
  const response = await context.request.get(
    (await page
      .getByRole("link", { name: "Download AI bundle", exact: true })
      .getAttribute("href")) as string,
  );
  expect(response.ok()).toBe(true);
  expect(response.headers()["content-type"]).toContain("zip");
  expect((await response.body()).subarray(0, 2).toString()).toBe("PK");
  expect(
    await page.evaluate(
      () => document.documentElement.scrollWidth <= innerWidth,
    ),
  ).toBe(true);
});

test("physical worlds show real backend state and bounded force actions", async ({
  page,
  context,
}) => {
  await createAccount(context, "world10");
  await page.goto("/studio/#physical-worlds");
  await page
    .getByRole("button", { name: "Open live simulation", exact: true })
    .click();
  await expect(
    page.getByRole("img", { name: /Live MuJoCo simulation/ }),
  ).toBeVisible();
  const responsePromise = page.waitForResponse(
    (r) => r.url().includes("/step") && r.request().method() === "POST",
  );
  await page
    .getByRole("button", { name: "Apply +X force", exact: true })
    .click();
  const response = await responsePromise;
  expect(response.ok()).toBe(true);
  const data = await response.json();
  expect(data.state.step).toBe(4);
  expect(data.state.position).toHaveLength(3);
  expect(data.state.action).toEqual([1, 0]);
  await page
    .getByRole("button", {
      name: "Load published controller demo",
      exact: true,
    })
    .click();
  await expect(page.getByText(/Previously trained checkpoint/)).toBeVisible();
  const policyStep = page.waitForResponse(
    (r) => r.url().includes("/step") && r.request().postDataJSON()?.policy_id,
  );
  await page
    .getByRole("button", { name: "Run trained policy", exact: true })
    .click();
  const policyResponse = await policyStep;
  expect(policyResponse.ok()).toBe(true);
  expect((await policyResponse.json()).state.action).not.toEqual([0, 0]);
  await page
    .getByRole("button", { name: "Pause policy playback", exact: true })
    .click();
  expect(
    await page.evaluate(
      () => document.documentElement.scrollWidth <= innerWidth,
    ),
  ).toBe(true);
});

test("uploaded model runs the autonomous proof and version-download cycle", async ({
  page,
  context,
}) => {
  await createAccount(context, "improve10");
  await page.goto("/studio/#improve");
  await page
    .getByRole("button", { name: "Load regression example", exact: true })
    .click();
  await expect(
    page.getByRole("button", { name: "Improve Model", exact: true }),
  ).toBeEnabled();
  await page
    .getByRole("button", { name: "Improve Model", exact: true })
    .click();
  await expect(
    page.getByRole("link", { name: "Download selected model", exact: true }),
  ).toBeVisible({ timeout: 90000 });
  const response = await context.request.get(
    (await page
      .getByRole("link", { name: "Original model", exact: true })
      .getAttribute("href")) as string,
  );
  expect(response.ok()).toBe(true);
  expect(await response.json()).toBeTruthy();
});
