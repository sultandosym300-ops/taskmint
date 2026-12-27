import type { Scene } from "three";
import { expect, test } from "@playwright/test";
import AxeBuilder from "@axe-core/playwright";
import { createAccount } from "./helpers";

test("Apple presentation, motion controls and protected Studio entry", async ({
  page,
}, info) => {
  const faults: string[] = [];
  page.on("pageerror", (error) => faults.push(error.message));
  page.on("response", (response) => {
    if (response.status() >= 400) faults.push(response.url());
  });
  if (info.project.name === "desktop") {
    await page.addInitScript(() => {
      const state = window as unknown as Window & {
        taskmintScenes: Scene[];
        __THREE_DEVTOOLS__: EventTarget;
      };
      state.taskmintScenes = [];
      state.__THREE_DEVTOOLS__ = new EventTarget();
      state.__THREE_DEVTOOLS__.addEventListener("observe", (event) => {
        const scene = (event as CustomEvent<Scene>).detail;
        if (scene.isScene) state.taskmintScenes.push(scene);
      });
    });
  }
  await page.goto("/");
  await expect(
    page.getByRole("heading", { name: "TASKMINT", exact: true }),
  ).toBeVisible();
  expect(
    await page.evaluate(
      () => document.documentElement.scrollWidth <= innerWidth,
    ),
  ).toBe(true);
  if (info.project.name === "desktop") {
    await expect(page.locator(".hero-art .core-canvas canvas")).toBeVisible();
    const section = await page
      .locator("#technology")
      .evaluate((el) => el.getBoundingClientRect().top + scrollY);
    await page.evaluate(
      (y) => scrollTo({ top: y + innerHeight * 0.8, behavior: "instant" }),
      section,
    );
    await expect
      .poll(() =>
        page
          .locator(".core-stage")
          .evaluate((el) => Math.round(el.getBoundingClientRect().top)),
      )
      .toBe(64);
  } else {
    await expect(page.locator(".hero-art canvas")).toHaveCount(0);
  }
  await page.getByRole("button", { name: "Proof Engine", exact: true }).click();
  await expect(
    page.locator(".core-detail").getByRole("heading", {
      name: "Proof Engine",
      exact: true,
    }),
  ).toBeVisible();
  if (info.project.name === "desktop") {
    await expect
      .poll(() =>
        page.evaluate(() => {
          const state = window as unknown as { taskmintScenes: Scene[] };
          const root = state.taskmintScenes
            .flatMap((scene) => scene.children)
            .filter((group) =>
              group.children.some(
                (child) => child.userData.module !== undefined,
              ),
            )
            .at(-1);
          const boards = root?.children.filter(
            (child) => child.userData.module !== undefined,
          );
          return boards?.length === 5
            ? boards[1].position.y - boards[0].position.y
            : 0;
        }),
      )
      .toBeGreaterThan(1.2);
  }
  await page.getByRole("button", { name: "Agents", exact: true }).click();
  await expect(
    page.getByText("Agent Lab available", { exact: true }),
  ).toBeVisible();
  await page.getByRole("link", { name: "Launch Studio", exact: true }).click();
  await expect(page).toHaveURL(/\/login\//);
  await expect(
    page.getByRole("heading", { name: "Welcome back." }),
  ).toBeVisible();
  expect(faults).toEqual([]);
});

test("real regression training, diagnostics, evidence and worlds through top tabs", async ({
  page,
  context,
}) => {
  await createAccount(context);
  await page.goto("/studio/");
  await expect(
    page.getByRole("button", { name: "Run regression demo" }),
  ).toBeEnabled();
  await expect(
    page.getByRole("navigation", { name: "Studio sections" }).getByRole("link"),
  ).toHaveCount(5);
  const audit = await new AxeBuilder({ page })
    .withTags(["wcag2a", "wcag2aa", "wcag21aa"])
    .analyze();
  expect(
    audit.violations.map((item) => ({
      id: item.id,
      nodes: item.nodes.map((node) => node.target),
    })),
  ).toEqual([]);
  await page.getByRole("button", { name: "Run regression demo" }).click();
  await page.getByRole("button", { name: "Read proof report" }).click();
  await expect(
    page.getByText("Verified improvement", { exact: true }),
  ).toBeVisible();
  const checkpoint = await page
    .getByRole("link", { name: "Download verified model" })
    .getAttribute("href");
  expect((await (await context.request.get(checkpoint!)).json()).version).toBe(
    "taskmint.mlp/1",
  );
  await page.getByRole("link", { name: "Research", exact: true }).click();
  await page.getByRole("link", { name: "Diagnostics", exact: true }).click();
  await expect(
    page.getByRole("heading", { name: "Data acquisition" }),
  ).toBeVisible();
  await page.getByRole("link", { name: "Evidence", exact: true }).click();
  await page.getByRole("link", { name: "Repair Memory", exact: true }).click();
  await expect(
    page.getByText("verified · synthetic", { exact: true }).first(),
  ).toBeVisible();
  await page.getByRole("link", { name: "Agents", exact: true }).click();
  await page.getByRole("button", { name: "Inspect", exact: true }).click();
  await page.getByRole("button", { name: "Select standard" }).click();
  await page.getByRole("button", { name: "Commit", exact: true }).click();
  await expect(page.getByText("Goal verified")).toBeVisible();
  await page.getByRole("button", { name: "Evaluate transfer" }).click();
  await expect(page.getByText("dispatch paired scenario")).toBeVisible();
  await page.getByRole("button", { name: "Use dark theme" }).click();
  await expect(page.locator(".studio")).toHaveAttribute("data-theme", "dark");
  expect(
    await page.evaluate(
      () => document.documentElement.scrollWidth <= innerWidth,
    ),
  ).toBe(true);
});

test("CSV and model upload still train a real binary classifier", async ({
  page,
  context,
}, info) => {
  await createAccount(context, "classifier");
  const model = await (
    await context.request.get("/api/v1/samples/classification/model")
  ).body();
  const csv = await (
    await context.request.get("/api/v1/samples/classification/dataset")
  ).body();
  const name = "classifier-" + info.project.name + "-" + Date.now();
  await page.goto("/studio/#models");
  await page.getByLabel("Model file").setInputFiles({
    name: name + ".json",
    mimeType: "application/json",
    buffer: model,
  });
  await page.getByRole("button", { name: "Register model" }).click();
  await expect(
    page.getByRole("heading", { name: name + ".json" }),
  ).toBeVisible();
  await page.getByRole("link", { name: "Datasets", exact: true }).click();
  await page
    .getByLabel("Dataset file")
    .setInputFiles({ name: name + ".csv", mimeType: "text/csv", buffer: csv });
  await page.getByRole("button", { name: "Register dataset" }).click();
  await expect(
    page.getByRole("heading", { name: name + ".csv" }),
  ).toBeVisible();
  await page.getByRole("link", { name: "Research", exact: true }).click();
  await expect(page.getByLabel("Primary metric")).toHaveValue("log_loss");
  await page.getByRole("button", { name: "Start experiment" }).click();
  await page.getByRole("button", { name: "Read proof report" }).click();
  await expect(
    page.getByText("Verified improvement", { exact: true }),
  ).toBeVisible();
});
