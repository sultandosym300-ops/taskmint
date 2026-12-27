import { expect, test } from "@playwright/test";
import { createAccount } from "./helpers";

test("repair scientist trains, explains findings and preserves independent evidence", async ({
  page,
  context,
}) => {
  await createAccount(context, "repair3");
  const faults: string[] = [];
  page.on("pageerror", (e) => faults.push(e.message));
  await page.goto("/studio/#scientist");
  await expect(
    page.getByRole("heading", { name: "AI Repair Scientist", exact: true }),
  ).toBeVisible();
  await page
    .getByRole("combobox", { name: "Study suite", exact: true })
    .selectOption("natural");
  await page
    .getByRole("combobox", { name: "Natural dataset", exact: true })
    .selectOption("wine");
  await page
    .getByRole("combobox", { name: "Model family", exact: true })
    .selectOption("linear");
  await page.getByRole("spinbutton", { name: "Seeds", exact: true }).fill("1");
  await page
    .getByRole("spinbutton", { name: "Trials per arm", exact: true })
    .fill("2");
  await page
    .getByRole("spinbutton", { name: "Epochs per trial", exact: true })
    .fill("2");
  await page
    .getByRole("button", { name: "Run repair study", exact: true })
    .click();
  await expect(page.getByText("completed", { exact: true })).toBeVisible({
    timeout: 45000,
  });
  await expect(
    page.getByRole("button", { name: "Failure Investigation", exact: true }),
  ).toBeVisible();
  for (const name of [
    "Failure Investigation",
    "Experiment Brain",
    "Repair Memory",
    "Scientific Benchmark",
    "Proof Reports",
  ]) {
    await page.getByRole("button", { name, exact: true }).click();
    expect(
      await page.evaluate(
        () => document.documentElement.scrollWidth <= innerWidth,
      ),
    ).toBe(true);
  }
  for (const format of ["JSON", "CSV", "PDF"]) {
    const downloading = page.waitForEvent("download");
    await page
      .getByRole("link", { name: "Export " + format, exact: true })
      .click();
    const file = await downloading;
    expect(await file.failure()).toBeNull();
  }
  await page.reload();
  await expect(page.getByText("completed", { exact: true })).toBeVisible();
  expect(faults).toEqual([]);
});
