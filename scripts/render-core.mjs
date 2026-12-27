// Render the current WebGL product into compact transparent fallback assets.
import { chromium } from "../frontend/node_modules/playwright/index.mjs";
import { fileURLToPath } from "node:url";
import { createRequire } from "node:module";
const sharp = createRequire(
  new URL("../frontend/package.json", import.meta.url),
)("sharp");

const browser = await chromium.launch({
  args: ["--use-angle=swiftshader", "--enable-unsafe-swiftshader"],
});
const modules = [
  "Model Inspector",
  "Failure Detective",
  "Experiment Brain",
  "Training Engine",
  "Proof Engine",
];
try {
  const page = await browser.newPage({
    viewport: { width: 1440, height: 900 },
    deviceScaleFactor: 3,
  });
  await page.goto(
    (process.env.TASKMINT_URL ?? "http://127.0.0.1:8740") + "/?render=core",
  );
  async function save(selector, filename) {
    const canvas = page.locator(selector + " .core-canvas.ready canvas");
    await canvas.waitFor();
    await page.waitForTimeout(1600);
    const data = await canvas.evaluate(
      (element) => element.toDataURL("image/png").split(",")[1],
    );
    const output = new URL("../frontend/public/" + filename, import.meta.url);
    await sharp(Buffer.from(data, "base64"))
      .trim()
      .webp({ quality: 98, effort: 6 })
      .toFile(fileURLToPath(output));
  }
  await save(".hero-art", "core.webp");
  await page
    .getByRole("button", { name: "Experiment Brain", exact: true })
    .scrollIntoViewIfNeeded();
  for (let index = 0; index < modules.length; index++) {
    await page
      .getByRole("button", { name: modules[index], exact: true })
      .click();
    await save(".core-sticky", "core-module-" + index + ".webp");
  }
  await page
    .getByRole("button", { name: "Experiment Brain", exact: true })
    .click();
  await save(".core-sticky", "core-exploded.webp");
} finally {
  await browser.close();
}
