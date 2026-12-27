import { chromium } from "../frontend/node_modules/playwright/index.mjs";
import { writeFile } from "node:fs/promises";

const browser = await chromium.launch();
try {
  const page = await browser.newPage();
  await page.goto(
    (process.env.TASKMINT_URL ?? "http://127.0.0.1:8740") + "/guide/",
  );
  const data = await page.evaluate(async () => {
    const video = document.createElement("video");
    video.src = "/neural-film.mp4";
    video.muted = true;
    video.playsInline = true;
    await new Promise((resolve, reject) => {
      video.onloadeddata = resolve;
      video.onerror = reject;
    });
    const canvas = document.createElement("canvas");
    canvas.width = 1280;
    canvas.height = 720;
    const paint = canvas.getContext("2d");
    const chunks = [];
    const recorder = new MediaRecorder(canvas.captureStream(30), {
      mimeType: "video/webm;codecs=vp8",
      videoBitsPerSecond: 2400000,
    });
    recorder.ondataavailable = (event) => chunks.push(event.data);
    const complete = new Promise((resolve) => {
      recorder.onstop = () => {
        const reader = new FileReader();
        reader.onload = () => resolve(reader.result.split(",")[1]);
        reader.readAsDataURL(new Blob(chunks, { type: "video/webm" }));
      };
    });
    recorder.start();
    await video.play();
    await new Promise((resolve) => {
      video.addEventListener("ended", resolve, { once: true });
      function draw() {
        paint.drawImage(video, 0, 0, 1280, 720);
        if (video.ended) resolve();
        else video.requestVideoFrameCallback(draw);
      }
      draw();
    });
    recorder.stop();
    return await complete;
  });
  await writeFile(
    new URL("../frontend/public/neural-film.webm", import.meta.url),
    Buffer.from(data, "base64"),
  );
} finally {
  await browser.close();
}
