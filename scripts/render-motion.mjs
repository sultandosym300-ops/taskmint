// Render the live original Core, with no borrowed footage or external encoder.
import { chromium } from "../frontend/node_modules/playwright/index.mjs";
import { writeFile } from "node:fs/promises";

const browser = await chromium.launch({
  args: ["--use-angle=swiftshader", "--enable-unsafe-swiftshader"],
});
try {
  const page = await browser.newPage({
    viewport: { width: 1180, height: 680 },
  });
  const url = process.env.TASKMINT_URL ?? "http://127.0.0.1:8740";
  await page.goto(url + "/?render=core");
  await page.locator("#technology").scrollIntoViewIfNeeded();
  const recording = await page.evaluate(async () => {
    const region = document.getElementById("technology");
    const top = region.getBoundingClientRect().top + scrollY;
    scrollTo({ top: top - innerHeight * 0.16, behavior: "instant" });
    const readiness = performance.now() + 8000;
    while (!region.querySelector("canvas") && performance.now() < readiness)
      await new Promise((resolve) => setTimeout(resolve, 50));
    if (!region.querySelector("canvas"))
      throw new Error("WebGL Core did not become ready");
    const frame = region.querySelector("canvas");
    const span = region.clientHeight - innerHeight * 0.86;
    const output = document.createElement("canvas");
    output.width = 1120;
    output.height = 630;
    const paint = output.getContext("2d");
    const chunks = [];
    const recording = new MediaRecorder(output.captureStream(30), {
      mimeType: "video/webm;codecs=vp8",
      videoBitsPerSecond: 4800000,
    });
    recording.ondataavailable = (event) => chunks.push(event.data);
    const completed = new Promise((resolve) => {
      recording.onstop = () => {
        const reader = new FileReader();
        reader.onload = () => resolve(reader.result.split(",")[1]);
        reader.readAsDataURL(new Blob(chunks, { type: "video/webm" }));
      };
    });
    const background = paint.createRadialGradient(585, 310, 50, 560, 305, 510);
    background.addColorStop(0, "#294935");
    background.addColorStop(1, "#101511");
    const start = performance.now();
    recording.start();
    await new Promise((resolve) => {
      function render(now) {
        const seconds = (now - start) / 1000;
        const raw = Math.min(1, Math.max(0, (seconds - 1) / 8));
        const progress = raw * raw * (3 - 2 * raw);
        scrollTo({
          top: top - innerHeight * 0.16 + progress * span,
          behavior: "instant",
        });
        paint.fillStyle = background;
        paint.fillRect(0, 0, 1120, 630);
        paint.strokeStyle = "#92c8a745";
        for (const radius of [190, 262]) {
          paint.beginPath();
          paint.arc(590, 314, radius, 0, Math.PI * 2);
          paint.stroke();
        }
        const ratio = Math.min(1010 / frame.width, 570 / frame.height);
        const w = frame.width * ratio,
          h = frame.height * ratio;
        paint.drawImage(frame, 580 - w / 2, 302 - h / 2, w, h);
        paint.font = "600 17px monospace";
        paint.fillStyle = "#b8f6c9";
        paint.fillText("TASKMINT CORE", 32, 44);
        paint.font = "13px monospace";
        paint.fillStyle = "#bcc9bf";
        paint.fillText("CGI MODULE STUDY", 929, 594);
        const title = region.querySelector(".core-detail h3").textContent;
        paint.font = "500 28px sans-serif";
        paint.fillStyle = "#f1f4ee";
        paint.fillText(
          progress < 0.05 || progress > 0.96 ? "Assembled" : title,
          32,
          587,
        );
        if (seconds < 10) requestAnimationFrame(render);
        else resolve();
      }
      requestAnimationFrame(render);
    });
    recording.stop();
    return await completed;
  });
  await writeFile(
    new URL("../frontend/public/core-motion.webm", import.meta.url),
    Buffer.from(recording, "base64"),
  );
} finally {
  await browser.close();
}
