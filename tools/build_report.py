#!/usr/bin/env python3
"""
Build the final report from ``report/template.md``.

The template holds the prose (theory, discussion, tables) and placeholders
that this script fills with material taken directly from the repository, so
the report always shows the code that was actually run and the output it
actually produced:

    @@CODE <path>@@     complete source file, in a collapsible <details> block
    @@LOG <stem>@@      console output of the script (outputs/<stem>.log)
    @@RUNTIME <stem>@@  wall-clock runtime of the script (from its log)
    @@SUMMARY@@         outputs/run_summary.md (written by run_all.py)
    @@ENV@@             software versions used for the run
    @@DATE@@            today's date

Outputs
-------
* ``REPORT.md``          (repository root) -- renders on GitHub, with
  figures, MathJax maths (display maths as ```math blocks) and collapsible
  source listings.
* ``report/REPORT.pdf``  -- the same report as a printable PDF: pandoc
  converts the Markdown to a self-contained HTML file (MathML maths,
  embedded images, syntax highlighting), then headless Chromium prints it
  (``tools/html_to_pdf.js``).  Intermediate files go to ``report/build/``.

Usage
-----
    python run_all.py              # first, to refresh figures/ and outputs/
    python tools/build_report.py   # REPORT.md + report/REPORT.pdf
    python tools/build_report.py --no-pdf

The PDF step needs ``pandoc`` (>= 2.11) and Node.js with the ``playwright``
package and its Chromium browser.  If either is missing, only REPORT.md is
written and a message explains what to install.
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "report" / "template.md"
REPORT_MD = ROOT / "REPORT.md"
BUILD_DIR = ROOT / "report" / "build"
REPORT_PDF = ROOT / "report" / "REPORT.pdf"
OUT_DIR = ROOT / "outputs"
CSS = ROOT / "tools" / "report.css"
PDF_SCRIPT = ROOT / "tools" / "html_to_pdf.js"

LANGUAGES = {".py": "python", ".js": "javascript", ".md": "markdown", ".css": "css"}


# --------------------------------------------------------------------------- #
# Placeholder expansion
# --------------------------------------------------------------------------- #
def read_log(stem: str) -> str:
    path = OUT_DIR / f"{stem}.log"
    if not path.exists():
        raise SystemExit(f"missing {path.relative_to(ROOT)}: run `python run_all.py` first")
    return path.read_text(encoding="utf-8")


def shorten_about_banner(text: str) -> str:
    """Replace the long ``qutip.about()`` banner by its version lines.

    The banner contains credits, the local installation path and a citation
    reminder, none of which belongs in a report.
    """
    start = text.find("QuTiP: Quantum Toolbox in Python")
    end_marker = "can be easily generated using `qutip.cite()`"
    end = text.find(end_marker)
    if start < 0 or end < 0:
        return text
    banner = text[start:end]
    keep = [ln for ln in banner.splitlines()
            if re.match(r"^(QuTiP|Numpy|Scipy|Cython|Matplotlib|Python) Version:|"
                        r"^(Number of CPUs|BLAS Info|Platform Info):", ln)]
    short = "[qutip.about() -- credits and install path omitted]\n" + "\n".join(keep)
    return text[:start] + short + text[end + len(end_marker):]


def expand_log(stem: str) -> str:
    text = shorten_about_banner(read_log(stem)).strip("\n")
    return (f"**Console output** (`outputs/{stem}.log`)\n\n"
            f"```text\n{text}\n```")


def expand_runtime(stem: str) -> str:
    m = re.search(r"\[exit code (\d+), ([\d.]+) s\]", read_log(stem))
    return m.group(2) if m else "?"


def expand_code(rel: str, details_open: bool = False) -> str:
    """Source file in a collapsible block (expanded for the PDF)."""
    path = ROOT / rel
    if not path.exists():
        raise SystemExit(f"template refers to missing file {rel}")
    code = path.read_text(encoding="utf-8").rstrip("\n")
    n_lines = code.count("\n") + 1
    lang = LANGUAGES.get(path.suffix, "")
    # The fence must be longer than any backtick run in the code itself.
    longest = max((len(r) for r in re.findall(r"`+", code)), default=0)
    fence = "`" * max(3, longest + 1)
    # Blank lines around the fenced block are required for Markdown inside
    # <details> to be rendered (GitHub and pandoc).
    tag = "<details open>" if details_open else "<details>"
    return (f"{tag}\n<summary>Full source code — <code>{rel}</code> "
            f"({n_lines} lines)</summary>\n\n"
            f"{fence}{lang}\n{code}\n{fence}\n\n</details>")


def expand_summary() -> str:
    path = OUT_DIR / "run_summary.md"
    if not path.exists():
        raise SystemExit("missing outputs/run_summary.md: run `python run_all.py` first")
    text = path.read_text(encoding="utf-8")
    text = re.sub(r"^# .*\n+", "", text)                        # drop its own title
    text = re.sub(r"\]\(([\w.-]+\.log)\)", r"](outputs/\1)", text)  # links relative to root
    return text.strip()


def environment_line() -> str:
    """Software versions, as recorded by run_all.py for the run."""
    path = OUT_DIR / "run_summary.md"
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.startswith("- Python"):
                return line[2:].strip()
    import qutip  # fall back to the current interpreter
    return f"Python {sys.version.split()[0]}, QuTiP {qutip.__version__}"


PLACEHOLDER = re.compile(r"@@([A-Z]+)(?: (\S+))?@@")


def expand(template: str, details_open: bool = False) -> str:
    """Replace every placeholder in a single pass.

    One pass matters: the inserted source files (this one included) contain
    placeholder-like text, which must be shown literally, not expanded again.
    ``details_open`` expands the source listings (for the PDF, which cannot
    be clicked open).
    """
    handlers = {
        "CODE": lambda rel: expand_code(rel, details_open),
        "LOG": expand_log,
        "RUNTIME": expand_runtime,
        "SUMMARY": lambda _: expand_summary(),
        "ENV": lambda _: environment_line(),
        "DATE": lambda _: date.today().isoformat(),
    }

    def replace(m: re.Match) -> str:
        name, arg = m.group(1), m.group(2)
        if name not in handlers:
            raise SystemExit(f"unknown placeholder {m.group(0)} in {TEMPLATE.name}")
        return handlers[name](arg)

    return PLACEHOLDER.sub(replace, template)


# --------------------------------------------------------------------------- #
# Flavours of the Markdown
# --------------------------------------------------------------------------- #
DISPLAY_MATH = re.compile(r"^\$\$\n(.*?)\n\$\$$", re.S | re.M)


def github_flavour(text: str) -> str:
    """Display maths as ```math blocks.

    Inside ``$$ ... $$`` GitHub still applies Markdown escapes, which eats
    the ``\\\\`` row separators of ``cases`` environments; a ```math block is
    passed to MathJax verbatim.
    """
    return DISPLAY_MATH.sub(lambda m: f"```math\n{m.group(1)}\n```", text)


# --------------------------------------------------------------------------- #
# PDF
# --------------------------------------------------------------------------- #
def build_pdf(markdown: str) -> bool:
    pandoc = shutil.which("pandoc")
    node = shutil.which("node")
    if not pandoc or not node:
        print("PDF skipped: needs `pandoc` and Node.js with `playwright` "
              "(npm i -g playwright && npx playwright install chromium).")
        return False

    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    md_path = BUILD_DIR / "REPORT.pdf.md"
    html_path = BUILD_DIR / "REPORT.html"
    md_path.write_text(markdown, encoding="utf-8")

    cmd = [pandoc, str(md_path),
           "--from", "markdown+gfm_auto_identifiers-implicit_figures",
           "--to", "html5", "--standalone", "--mathml", "--embed-resources",
           "--resource-path", str(ROOT),
           "--highlight-style", "tango",
           "--css", str(CSS),
           "--metadata", "pagetitle=QuTiP Relaxometry — Technical Report",
           "--output", str(html_path)]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        print(proc.stderr)
        raise SystemExit("pandoc failed")
    warnings = [ln for ln in proc.stderr.splitlines() if ln.strip()]
    for ln in warnings:
        print(f"  pandoc: {ln}")

    proc = subprocess.run([node, str(PDF_SCRIPT), str(html_path), str(REPORT_PDF)],
                          capture_output=True, text=True, cwd=ROOT)
    if proc.returncode != 0:
        print(proc.stderr)
        print("PDF skipped: Chromium printing failed (is `playwright` installed for Node?)")
        return False
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--no-pdf", action="store_true", help="only write REPORT.md")
    args = parser.parse_args()

    template = TEMPLATE.read_text(encoding="utf-8")
    header = ("<!-- Generated by tools/build_report.py from report/template.md. "
              "Edit the template, not this file. -->\n\n")
    # The GitHub flavour is applied to the template, before code and logs
    # are inserted, so that it can never alter a source listing.
    REPORT_MD.write_text(header + expand(github_flavour(template)), encoding="utf-8")
    print(f"wrote {REPORT_MD.relative_to(ROOT)}  ({REPORT_MD.stat().st_size / 1024:.0f} kB)")

    if not args.no_pdf and build_pdf(expand(template, details_open=True)):
        print(f"wrote {REPORT_PDF.relative_to(ROOT)}  "
              f"({REPORT_PDF.stat().st_size / 1024 / 1024:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
