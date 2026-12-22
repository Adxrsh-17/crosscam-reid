import { mkdirSync } from "node:fs";
import { resolve } from "node:path";
import { expect, test } from "@playwright/test";

// Tiny helper generating a valid solid/striped PNG using Node zlib (no external deps).
import { deflateSync } from "node:zlib";

function crc32(buf: Buffer): number {
  let c = 0xffffffff;
  for (let i = 0; i < buf.length; i++) {
    c ^= buf[i];
    for (let k = 0; k < 8; k++) {
      c = (c >>> 1) ^ (0xedb88320 & -(c & 1));
    }
  }
  return (c ^ 0xffffffff) >>> 0;
}

function pngChunk(type: string, data: Buffer): Buffer {
  const len = Buffer.alloc(4);
  len.writeUInt32BE(data.length, 0);
  const typeBuf = Buffer.from(type, "ascii");
  const crcBuf = Buffer.alloc(4);
  crcBuf.writeUInt32BE(crc32(Buffer.concat([typeBuf, data])), 0);
  return Buffer.concat([len, typeBuf, data, crcBuf]);
}

function makeStripedPng(seed: number, width = 128, height = 256): Buffer {
  const rows: Buffer[] = [];
  for (let y = 0; y < height; y++) {
    const band = Math.floor(y / 16);
    const r = (seed * 73 + band * 59) % 256;
    const g = (seed * 37 + band * 113) % 256;
    const b = (seed * 97 + band * 29) % 256;
    const row = Buffer.alloc(1 + width * 3);
    row[0] = 0; // filter none
    for (let x = 0; x < width; x++) {
      const off = 1 + x * 3;
      row[off] = r;
      row[off + 1] = g;
      row[off + 2] = b;
    }
    rows.push(row);
  }
  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(width, 0);
  ihdr.writeUInt32BE(height, 4);
  ihdr[8] = 8; // bit depth
  ihdr[9] = 2; // RGB
  const idat = deflateSync(Buffer.concat(rows));
  return Buffer.concat([
    Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]),
    pngChunk("IHDR", ihdr),
    pngChunk("IDAT", idat),
    pngChunk("IEND", Buffer.alloc(0)),
  ]);
}

const shotDir = resolve("..", "_private", "ui_screenshots");

test("enrol, known match, stranger check, bad file error, and narrow viewport", async ({ page }) => {
  mkdirSync(shotDir, { recursive: true });
  const runId = Date.now();
  const targetName = `E2E Target ${runId}`;
  const knownImg = makeStripedPng(17);
  const strangerImg = makeStripedPng(211);

  await page.goto("/");
  await expect(page.getByTestId("health-badge")).toContainText("ONLINE");
  await expect(page.getByTestId("health-badge")).toContainText("osnet_x1_0_s42_ep60");

  // 1. Enrol target
  await page.getByLabel(/Target name/i).fill(targetName);
  await page.getByLabel(/Images \(1 to 5\)/i).setInputFiles({
    name: "target.png",
    mimeType: "image/png",
    buffer: knownImg,
  });
  await page.getByRole("button", { name: /^Enrol Target$/i }).click();
  await expect(page.getByTestId("enrol-message")).toContainText(`Enrolled "${targetName}"`);

  // 2. Identify known image -> KNOWN
  await page.getByLabel(/Query image/i).setInputFiles({
    name: "known_query.png",
    mimeType: "image/png",
    buffer: knownImg,
  });
  await page.getByRole("button", { name: /^Identify$/i }).click();
  await expect(page.getByTestId("decision-badge")).toContainText(/known/i);
  await page.screenshot({ path: resolve(shotDir, "01_desktop_known.png"), fullPage: true });

  // 3. Identify different synthetic image (assert valid decision shown)
  await page.getByLabel(/Query image/i).setInputFiles({
    name: "stranger_query.png",
    mimeType: "image/png",
    buffer: strangerImg,
  });
  await page.getByRole("button", { name: /^Identify$/i }).click();
  await expect(page.getByTestId("results-panel")).toBeVisible();
  await page.screenshot({ path: resolve(shotDir, "02_desktop_other.png"), fullPage: true });

  // 4. Bad file -> readable error
  await page.getByLabel(/Query image/i).setInputFiles({
    name: "fake.jpg",
    mimeType: "image/jpeg",
    buffer: Buffer.from("not an image"),
  });
  await page.getByRole("button", { name: /^Identify$/i }).click();
  await expect(page.getByTestId("identify-error")).toContainText(/not a valid readable image/i);
  await page.screenshot({ path: resolve(shotDir, "03_desktop_error.png"), fullPage: true });

  // 5. Narrow screen (mobile viewport) layout check
  await page.setViewportSize({ width: 390, height: 844 });
  await page.screenshot({ path: resolve(shotDir, "04_mobile_390.png"), fullPage: true });
});
