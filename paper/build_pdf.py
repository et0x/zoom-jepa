"""Compile paper/paper.html to a publication-typeset PDF via headless Edge/Chrome,
verify page count and text integrity with PyMuPDF (fitz) when available, and optionally
render page preview PNGs for visual inspection.

Usage:
    python paper/build_pdf.py
    python paper/build_pdf.py --preview-dir path/to/previews
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

PAPER_DIR = Path(__file__).resolve().parent
HTML_PATH = PAPER_DIR / "paper.html"
PDF_PATH = PAPER_DIR / "Zoom_JEPA_Michael_Jon_Scott.pdf"

BROWSER_CANDIDATES = [
    Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
    Path(r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"),
    Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
    Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
    Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"),
    Path("/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge"),
]


def find_browser() -> Path:
    for cand in BROWSER_CANDIDATES:
        if cand.exists():
            return cand
    for name in ("google-chrome", "chromium", "chromium-browser", "chrome", "msedge"):
        found = shutil.which(name)
        if found:
            return Path(found)
    raise FileNotFoundError(
        "No Chromium-based browser (Chrome, Chromium, or Edge) found for headless PDF printing."
    )


def compile_html_to_pdf(html_path: Path, pdf_path: Path) -> None:
    if not html_path.exists():
        raise FileNotFoundError(f"Missing HTML manuscript: {html_path}")
    browser = find_browser()
    file_url = html_path.resolve().as_uri()

    with tempfile.TemporaryDirectory(prefix="zoom_jepa_pdf_") as user_data_dir:
        cmd = [
            str(browser),
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            "--disable-extensions",
            "--run-all-compositor-stages-before-draw",
            "--virtual-time-budget=12000",
            "--no-pdf-header-footer",
            f"--user-data-dir={user_data_dir}",
            f"--print-to-pdf={pdf_path.resolve()}",
            file_url,
        ]
        print(f"[build_pdf] Browser: {browser.name}")
        print(f"[build_pdf] Input:   {html_path}")
        print(f"[build_pdf] Output:  {pdf_path}")
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        if proc.returncode != 0 or not pdf_path.exists() or pdf_path.stat().st_size < 10_000:
            print("[build_pdf] STDOUT:", proc.stdout, file=sys.stderr)
            print("[build_pdf] STDERR:", proc.stderr, file=sys.stderr)
            raise RuntimeError(
                f"Headless print-to-pdf failed (rc={proc.returncode}, exists={pdf_path.exists()})"
            )
    size_mb = pdf_path.stat().st_size / (1024 * 1024)
    print(f"[build_pdf] PDF written successfully: {pdf_path} ({size_mb:.2f} MB)")


def verify_and_render_previews(
    pdf_path: Path,
    preview_dir: Path | None = None,
    dpi: int = 150,
) -> int:
    try:
        import fitz  # PyMuPDF
    except ImportError:
        print("[build_pdf] PyMuPDF (fitz) not installed; skipping page-text verification.")
        return -1

    if preview_dir is not None:
        preview_dir.mkdir(parents=True, exist_ok=True)
        for old in preview_dir.glob("page_*.png"):
            old.unlink()

    doc = fitz.open(str(pdf_path))
    doc.set_metadata(
        {
            "title": "Think Coarse, Act Fine: Graph-Free Recursive Quasimetric Flow Planning in Frozen JEPA World Models",
            "author": "Michael Jon Scott",
            "subject": "Graph-Free Recursive Quasimetric Flow Planning in Frozen JEPA World Models (Zoom-JEPA)",
            "keywords": "JEPA, world models, quasimetric, conditional flow matching, hierarchical planning, model predictive control",
        }
    )
    tmp_pdf = pdf_path.with_suffix(".meta.tmp.pdf")
    doc.save(str(tmp_pdf), garbage=3, deflate=True)
    doc.close()
    tmp_pdf.replace(pdf_path)

    doc = fitz.open(str(pdf_path))
    n_pages = len(doc)
    print(f"[build_pdf] Verified PDF page count: {n_pages}")
    zoom = dpi / 72.0
    mat = fitz.Matrix(zoom, zoom)

    for idx in range(n_pages):
        page = doc[idx]
        text = page.get_text("text").strip()
        first_line = text.splitlines()[0][:80] if text else "<no text>"
        if preview_dir is not None:
            pix = page.get_pixmap(matrix=mat, alpha=False)
            out_png = preview_dir / f"page_{idx + 1:02d}.png"
            pix.save(str(out_png))
            print(
                f"  page {idx + 1:02d}/{n_pages:02d}: {pix.width}x{pix.height} px | "
                f"{len(text):5d} chars | {first_line!r}"
            )
        else:
            print(f"  page {idx + 1:02d}/{n_pages:02d}: {len(text):5d} chars | {first_line!r}")
    doc.close()
    if preview_dir is not None:
        print(f"[build_pdf] Preview PNGs saved to: {preview_dir}")
    return n_pages


def main() -> None:
    parser = argparse.ArgumentParser(description="Compile paper/paper.html to PDF.")
    parser.add_argument(
        "--preview-dir",
        type=Path,
        default=Path(os.environ["ZOOM_JEPA_PREVIEW_DIR"])
        if os.environ.get("ZOOM_JEPA_PREVIEW_DIR")
        else None,
        help="Optional directory to save per-page PNG previews for visual inspection.",
    )
    parser.add_argument("--dpi", type=int, default=150, help="Preview PNG DPI (default: 150).")
    args = parser.parse_args()

    compile_html_to_pdf(HTML_PATH, PDF_PATH)
    n_pages = verify_and_render_previews(PDF_PATH, args.preview_dir, dpi=args.dpi)
    if n_pages != -1 and n_pages < 6:
        raise RuntimeError(f"Unexpectedly short PDF ({n_pages} pages); inspect layout!")


if __name__ == "__main__":
    main()
