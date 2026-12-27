import { expect, test } from "@playwright/test";

test.use({ deviceScaleFactor: 2, reducedMotion: "no-preference" });
test("presentation uses high-density antialiased rendering and the original HD film", async ({
  page,
}) => {
  await page.goto("/");
  const canvas = page.locator(".hero-art canvas");
  await expect(canvas).toBeVisible();
  const frame = await canvas.evaluate((c) => {
    const canvas = c as HTMLCanvasElement;
    const box = canvas.getBoundingClientRect();
    return {
      width: canvas.width,
      cssWidth: box.width,
      antialias: canvas.getContext("webgl2")?.getContextAttributes()?.antialias,
    };
  });
  expect(frame.antialias).toBe(true);
  expect(frame.width / frame.cssWidth).toBeGreaterThanOrEqual(1.9);
  const poster = await page.evaluate(async () => {
    const image = new Image();
    image.src = "/core.webp";
    await image.decode();
    return image.naturalWidth;
  });
  expect(poster).toBeGreaterThanOrEqual(1000);
  await page.locator(".cinema-section").scrollIntoViewIfNeeded();
  await expect
    .poll(() =>
      page
        .locator(".cinema-frame video")
        .evaluate((v) => (v as HTMLVideoElement).videoWidth),
    )
    .toBe(1920);
  expect(
    await page
      .locator(".cinema-frame video")
      .evaluate((v) => (v as HTMLVideoElement).currentSrc),
  ).toContain("neural-film.mp4");
});
