import { expect, test } from "@playwright/test";
import { createAccount } from "./helpers";

test("real research benchmark, evidence views, exports and saved history", async ({
  page,
  context,
}) => {
  await createAccount(context, "benchmark");
  const faults: string[] = [];
  page.on("pageerror", (error) => faults.push(error.message));
  await page.goto("/studio/#benchmark");
  await expect(
    page.getByRole("heading", { name: "Research Benchmark", exact: true }),
  ).toBeVisible();
  await page.getByRole("combobox", { name: "Dataset", exact: true }).selectOption("wine");
  await page.getByLabel("Seeds", { exact: true }).fill("1");
  await page.getByLabel("Maximum trials per search").fill("2");
  await page.getByLabel("Epochs per search trial").fill("2");
  await page.getByLabel("CPU and wall cap per arm (s)").fill("3");
  await page
    .getByRole("button", { name: "Run benchmark", exact: true })
    .click();
  await expect(page.getByText("completed", { exact: true })).toBeVisible({
    timeout: 40000,
  });
  await expect(page.locator(".benchmark-bars .benchmark-bar-row")).toHaveCount(
    6,
  );
  expect(
    await page.evaluate(
      () => document.documentElement.scrollWidth <= innerWidth,
    ),
  ).toBe(true);
  await page
    .getByRole("button", { name: "Experiment Brain", exact: true })
    .click();
  await expect(
    page.getByText("A reproducible statistical heuristic", { exact: false }),
  ).toBeVisible();
  await page
    .getByRole("button", { name: "Memory Impact", exact: true })
    .click();
  await expect(
    page.getByText("Cold start and memory-assisted runs", { exact: false }),
  ).toBeVisible();
  await page
    .getByRole("button", { name: "Scientific Report", exact: true })
    .click();
  for (const format of ["JSON", "CSV", "PDF"]) {
    const downloadPromise = page.waitForEvent("download");
    await page.getByRole("link", { name: `Export ${format}` }).click();
    const download = await downloadPromise;
    expect(download.suggestedFilename()).toMatch(
      new RegExp(`\\.${format.toLowerCase()}$`),
    );
    expect(await download.failure()).toBeNull();
  }
  await page.reload();
  await expect(page.getByText("completed", { exact: true })).toBeVisible();
  await page
    .getByRole("button", { name: "Load published study", exact: true })
    .click();
  await expect(
    page.getByText("Published reference study", { exact: false }),
  ).toBeVisible();
  expect(faults).toEqual([]);
});
