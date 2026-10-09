#!/usr/bin/env node
// Screenshots the latest finished public chat (every turn it shows) for the
// token image and social cards. Runs next to the chat driver:
//   PLAYWRIGHT_MODULE=/root/sea-chat/og/node_modules/playwright/index.mjs \
//   SEA_OG_DIR=/root/sea-chat/og/out node chat/scripts/og-snapshot.mjs
import { mkdir, readFile, rename, writeFile } from "node:fs/promises";
import { join } from "node:path";

const { chromium } = await import(process.env.PLAYWRIGHT_MODULE ?? "playwright");
const driver = process.env.SEA_DRIVER_URL ?? "http://127.0.0.1:8788";
const site = process.env.SEA_SITE_URL ?? "https://chat.staccpad.fun";
const out = process.env.SEA_OG_DIR ?? "/root/sea-chat/og/out";
const every = Number(process.env.SEA_OG_INTERVAL_MS ?? 60_000);
await mkdir(out, { recursive: true });

const escape = text => String(text ?? "").replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
/** 1200x630 link-preview card: brand on the left, the chat itself on the right. */
async function socialCard(browser, png, generation) {
  const page = await browser.newPage({ viewport: { width: 1200, height: 630 }, deviceScaleFactor: 1 });
  try {
    const minutes = generation.seconds ? `${Math.round(generation.seconds / 60)} MIN ON-CHAIN` : "COMPUTED ON-CHAIN";
    await page.setContent(`<!doctype html><html><head>
      <link href="https://fonts.googleapis.com/css2?family=Barlow+Condensed:wght@800&family=IBM+Plex+Mono:wght@500&display=block" rel="stylesheet">
      <style>
        body { margin: 0; width: 1200px; height: 630px; display: grid; grid-template-columns: 430px 1fr; background: #171b19; color: #ecf1e7; overflow: hidden; }
        .brand { padding: 46px 40px; display: flex; flex-direction: column; border-right: 1px solid #3c4639; }
        .mark { font: 800 40px/1 "Barlow Condensed", Impact, sans-serif; letter-spacing: -1px; }
        .mark b { color: #171b19; background: #d6ff49; font: 500 13px "IBM Plex Mono", monospace; padding: 4px 6px; margin-left: 8px; vertical-align: 8px; }
        h1 { margin: auto 0 0; font: 800 82px/0.86 "Barlow Condensed", Impact, sans-serif; letter-spacing: -2px; text-transform: uppercase; }
        h1 em { font-style: normal; color: #d6ff49; }
        .meta { margin-top: 22px; font: 500 14px/1.6 "IBM Plex Mono", monospace; letter-spacing: 1px; color: #b4c2ac; }
        .chat { overflow: hidden; display: flex; align-items: flex-start; justify-content: center; background: #1d221f; }
        .chat img { width: 100%; height: auto; }
      </style></head><body>
      <div class="brand"><div class="mark">STACCPAD<b>CHAT</b></div>
        <h1>Qwen3-8B.<br><em>Every token</em><br>on-chain.</h1>
        <div class="meta">A SOCIAL EXPERIMENT, ON CREKK<br>${escape(minutes)} · FREE · PUBLIC<br>CHAT.STACCPAD.FUN</div></div>
      <div class="chat"><img src="data:image/png;base64,${png.toString("base64")}"></div>
    </body></html>`, { waitUntil: "networkidle", timeout: 30_000 });
    await page.evaluate(() => document.fonts.ready);
    const temp = join(out, ".card.png");
    await page.screenshot({ path: temp });
    await rename(temp, join(out, "card.png"));
  } finally { await page.close(); }
}

async function snap(generation) {
  const browser = await chromium.launch();
  try {
    const page = await browser.newPage({ viewport: { width: 1280, height: 1000 }, deviceScaleFactor: 1.5 });
    await page.goto(`${site}/chat/${generation.id}`, { waitUntil: "domcontentloaded", timeout: 60_000 });
    await page.waitForSelector("article.message-model:not(.message-pending)", { timeout: 60_000 });
    await page.waitForTimeout(1500); // Fonts and the transaction grid settle.
    // The chat panel only: from its status bar through the message box.
    await page.locator(".console-shell .chat").scrollIntoViewIfNeeded();
    const chat = await page.locator(".console-shell .chat").boundingBox();
    const form = await page.locator("#prompt-form").boundingBox();
    const clip = { x: chat.x, y: chat.y, width: chat.width, height: form.y + form.height + 14 - chat.y };
    const temp = join(out, `.${generation.id}.png`);
    await page.screenshot({ path: temp, clip });
    await rename(temp, join(out, `${generation.id}.png`));
    const latest = join(out, ".latest.png");
    await page.screenshot({ path: latest, clip });
    await rename(latest, join(out, "latest.png"));
    await socialCard(browser, await readFile(join(out, "latest.png")), generation);
    await writeFile(join(out, "latest.json"), JSON.stringify({
      id: generation.id, prompt: generation.prompt, reply: generation.reply, finishedAt: generation.finishedAt,
      capturedAt: new Date().toISOString(),
    }) + "\n");
    console.log(JSON.stringify({ event: "og-snapshot", id: generation.id, finishedAt: generation.finishedAt }));
  } finally {
    await browser.close();
  }
}

let captured = "";
for (;;) {
  try {
    const { generations } = await (await fetch(`${driver}/api/generations`, { signal: AbortSignal.timeout(15_000) })).json();
    const latest = generations.find(g => g.stage === "done" && g.reply);
    const key = latest && `${latest.id}:${latest.finishedAt}`;
    if (latest && key !== captured) {
      await snap(latest);
      captured = key;
    }
  } catch (error) {
    console.error(JSON.stringify({ event: "og-snapshot-error", error: String(error?.message ?? error) }));
  }
  await new Promise(resolve => setTimeout(resolve, every));
}
