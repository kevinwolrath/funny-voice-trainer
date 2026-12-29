// Usage: node flow.cjs URL WAV SCREENSHOT_DIR CSV_FOLDER ORIGINALS_FOLDER. Run by tests/test_web.py.
const { chromium } = require("playwright");
const assert = require("node:assert");
const [url, wav, shots, folder, originals] = process.argv.slice(2);

async function open(args, permissions) {
  const browser = await chromium.launch({ args });
  const context = await browser.newContext({ permissions, viewport: { width: 900, height: 1100 } });
  const page = await context.newPage();
  page.setDefaultTimeout(10000);
  page.on("pageerror", (error) => { console.error(error); process.exitCode = 1; });
  page.on("console", (m) => { if (/Content Security/.test(m.text())) { console.error(m.text()); process.exitCode = 1; } });
  await page.goto(url);
  await page.getByRole("heading", { name: "Kevin" }).waitFor();
  return { browser, page };
}

(async () => {
  const denied = await open([], []);
  await denied.page.click("#mic");
  await denied.page.getByText(/microphone (is blocked|was found)/i).waitFor();
  assert(await denied.page.isDisabled("#save"));
  await denied.browser.close();

  const { browser, page } = await open(["--use-fake-device-for-media-stream", "--use-fake-ui-for-media-stream"], ["microphone"]);
  assert.equal(await page.getByText(/permission|agrees to this/i).count(), 0);
  await page.fill("#speaker", "Zoë the Great");
  await page.check("[name=mood][value=sarcastic]", { force: true });
  await page.click("#idea");
  assert((await page.inputValue("#dialogue")).length > 5);
  await page.click("#mic");
  await page.waitForTimeout(1200);
  await page.click("#mic");
  await page.waitForSelector("#preview:not([hidden])");
  const length = await page.$eval("#preview", (a) => new Promise((r) => (a.readyState ? r(a.duration) : (a.onloadedmetadata = () => r(a.duration)))));
  assert(length > 0.5, `recorded ${length}s`);
  await page.screenshot({ path: `${shots}/record.png`, fullPage: true });
  await page.click("#save");
  await page.getByText("Saved a sarcastic clip for Zoë the Great.").waitFor();

  await page.fill("#custom-mood", "Grumpy Robot");
  await page.fill("#dialogue", "Beep boop");
  await page.setInputFiles("#file", wav);
  await page.click("#save:enabled");
  await page.getByText("Saved a grumpy robot clip").waitFor();
  const zoe = page.locator("article", { hasText: "Zoë the Great" });
  await zoe.getByText("2 clips").waitFor(); // The list refreshes after the message.
  assert.equal(await zoe.locator("li").count(), 2);
  assert(await zoe.locator("li").first().isHidden()); // Lists start closed.
  await zoe.locator("summary").click();
  await zoe.getByText("Beep boop").waitFor();

  await page.click("#bulk summary");
  await page.fill("#folder", folder);
  await page.click("#import");
  await page.getByText("Added 2 clips.").waitFor();
  await page.getByText("Line 4, lost.wav: This file is not in the folder.").waitFor();
  await page.getByRole("heading", { name: "Folder Fred" }).waitFor();
  assert(await zoe.getByText("Beep boop").isVisible()); // An open list stays open when the page updates,
  assert(await page.getByText("Added from Python").isHidden()); // and the others stay closed.
  await zoe.locator("summary").click();
  await zoe.getByText("Beep boop").waitFor({ state: "hidden" });
  await zoe.locator("summary").click();
  await page.screenshot({ path: `${shots}/library.png`, fullPage: true });
  await page.click("#linking summary");
  await page.getByText("Copied into the app: 3 clips. Linked: 2 clips.").waitFor();
  await page.fill("#link-folder", originals);
  await page.click("#link");
  await page.getByText("Linked 1 clip. No original was found there for 2 clips, so the app kept its own.").waitFor();
  await page.getByText("Copied into the app: 2 clips. Linked: 3 clips.").waitFor();
  await page.locator("#linking").screenshot({ path: `${shots}/linking.png` });
  await page.locator("#bulk").screenshot({ path: `${shots}/import.png` });

  await page.click("#tab-train");
  await page.selectOption("#train-speaker", "Zoë the Great");
  await page.check("[value=runpod]");
  await page.click("#start-training");
  await page.getByText("Spends at most US$2.00").waitFor();
  assert(await page.isDisabled("#cloud-ok"));
  await page.screenshot({ path: `${shots}/cloud.png` });
  await page.getByRole("button", { name: "Cancel" }).click();
  assert(await page.isHidden("#job"));
  await page.check("[value=local]");
  await page.click("#start-training");
  await page.getByText("voice is ready (version 1)").waitFor();
  await page.getByText(/Finished in \d+ s\. Open Speak/).waitFor();
  await page.screenshot({ path: `${shots}/train.png`, fullPage: true });

  await page.click("#tab-speak");
  await page.check("[name=speak-mood][value=sarcastic]", { force: true });
  await page.fill("#speech", "I pooped my pants!");
  await page.click("#talk");
  await page.waitForSelector("#result:not([hidden])");
  const [download] = await Promise.all([page.waitForEvent("download"), page.click("#download")]);
  assert.equal(download.suggestedFilename(), "Zoë the Great sarcastic.wav");
  await page.screenshot({ path: `${shots}/speak.png`, fullPage: true });
  await page.fill("#speech", "Hello <spooky>there</>");
  await page.click("#talk");
  await page.locator("#spoken-notes").getByText('has no mood "spooky"').waitFor();
  await page.click("#compare");
  await page.locator("#comparison-list").getByText('has no mood "spooky"').waitFor();
  await page.waitForSelector("#talk:not([disabled])");
  await page.screenshot({ path: `${shots}/speak-missing-mood.png`, fullPage: true });
  await page.setViewportSize({ width: 360, height: 740 });
  for (const tab of ["record", "train", "speak"]) {
    await page.click(`#tab-${tab}`);
    assert(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), `${tab} overflows`);
  }
  await page.click("#tab-speak");
  page.once("dialog", (dialog) => dialog.accept());
  await page.click("#delete-version");
  await page.waitForSelector("#no-voices:not([hidden])");

  await page.click("#tab-train");
  await page.selectOption("#train-speaker", "Folder Fred");
  await page.click("#start-training");
  await page.getByText("Step 3 of 9").waitFor();
  page.once("dialog", (dialog) => dialog.dismiss());
  await page.click("#cancel-training");
  await page.locator("#job").screenshot({ path: `${shots}/stop.png` });
  await page.click("#finish-training");
  await page.getByText("Stopped at step 3 of 9.").waitFor();
  await page.getByText(/The voice was saved\. Finished in/).waitFor();
  assert(await page.isHidden("#job-stop"));
  await browser.close();
})().catch((error) => { console.error(error); process.exit(1); });
