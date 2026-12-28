import { expect, test } from "@playwright/test";
import { createAccount } from "./helpers";

test("research session shows a persisted planner decision without claiming dispatch", async ({ page, context }) => {
  await createAccount(context, "phase5-planner");
  await page.goto("/studio/#research-sessions");
  await expect(page.getByRole("heading", { name: "Evidence guided research" })).toBeVisible();
  await page.getByLabel("Research goal").fill("Compare two optimizer methods using a frozen validation protocol");
  await page.getByRole("button", { name: "Create assisted session" }).click();
  await expect(page.getByRole("heading", { name: "Planner’s next action" })).toBeVisible();
  await expect(page.getByText("DEFINE_HYPOTHESIS", { exact: true })).toBeVisible();
  await page.getByLabel("Falsifiable assertion").fill("Optuna lowers log loss by at least 0.02 compared with the fixed baseline");
  await page.getByLabel("Independent variable").fill("optimizer");
  await page.getByLabel("Dependent metric").fill("log_loss");
  await page.getByLabel("Control").fill("taskmint_cold");
  await page.getByRole("button", { name: "Save hypothesis version" }).click();
  await expect(page.getByText("v1 · DRAFT", { exact: true })).toBeVisible();
  await expect(page.getByText("CAPTURE_SOURCE_SNAPSHOT", { exact: true })).toBeVisible();
  await expect(page.getByText(/dispatch: not started/)).toBeVisible();
});
