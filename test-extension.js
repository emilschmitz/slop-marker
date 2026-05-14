const puppeteer = require('puppeteer-core');
const { execSync } = require('child_process');

(async () => {
  // Try to find Chromium installed by agent-browser or system
  const executablePath = '/usr/bin/google-chrome'; // standard linux path
  const extensionPath = '/home/emil/slop-marker/dist';
  
  const browser = await puppeteer.launch({
    executablePath,
    headless: false, // Must be headed for extensions
    args: [
      `--disable-extensions-except=${extensionPath}`,
      `--load-extension=${extensionPath}`,
      '--no-sandbox'
    ]
  });

  const page = await browser.newPage();
  await page.goto('https://example.com');
  
  // To get the extension ID, we can look at the background targets
  const targets = await browser.targets();
  const extensionTarget = targets.find(t => t.type() === 'service_worker' || t.url().includes('chrome-extension://'));
  if (!extensionTarget) {
    console.log("Extension target not found");
    await browser.close();
    return;
  }
  
  const extensionUrl = extensionTarget.url();
  const extensionId = extensionUrl.split('/')[2];
  console.log('Extension ID:', extensionId);
  
  const popupPage = await browser.newPage();
  await popupPage.goto(`chrome-extension://${extensionId}/popup.html`);
  
  // Wait for the button and click it
  await popupPage.waitForSelector('[data-scan-page]');
  await popupPage.click('[data-scan-page]');
  
  console.log("Clicked scan page. Waiting for result...");
  
  // Check the status
  await new Promise(r => setTimeout(r, 5000));
  
  const result = await popupPage.evaluate(() => {
    return document.querySelector('[data-result]').innerText;
  });
  
  console.log("Result:", result);
  await browser.close();
})();
