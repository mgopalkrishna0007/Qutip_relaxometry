#!/usr/bin/env node
/*
 * Print a self-contained HTML file to an A4 PDF with headless Chromium.
 *
 * Usage:  node tools/html_to_pdf.js <input.html> <output.pdf>
 *
 * Called by tools/build_report.py.  Needs Node.js and the `playwright`
 * package with its Chromium browser (`npm i -g playwright` and
 * `npx playwright install chromium`).  Chromium renders the MathML
 * produced by pandoc natively, so no LaTeX installation is required.
 */
const path = require("path");
const { chromium } = require("playwright");

async function main() {
  const [input, output] = process.argv.slice(2);
  if (!input || !output) {
    console.error("usage: node html_to_pdf.js <input.html> <output.pdf>");
    process.exit(2);
  }
  const browser = await chromium.launch();
  try {
    const page = await browser.newPage();
    await page.goto("file://" + path.resolve(input), { waitUntil: "load" });
    // Images are embedded as data URIs; wait until every one has decoded.
    await page.evaluate(() =>
      Promise.all(Array.from(document.images, (img) => img.decode().catch(() => {})))
    );
    await page.pdf({
      path: output,
      format: "A4",
      printBackground: true,
      margin: { top: "16mm", bottom: "18mm", left: "15mm", right: "15mm" },
      displayHeaderFooter: true,
      headerTemplate: "<div></div>",
      footerTemplate:
        '<div style="font-size:8px;color:#777;width:100%;text-align:center;">' +
        'QuTiP Relaxometry — Technical Report · page <span class="pageNumber"></span>' +
        ' of <span class="totalPages"></span></div>',
    });
  } finally {
    await browser.close();
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
