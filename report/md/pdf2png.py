"""Chuyển các hình PDF trong report/figures/ sang PNG cho bản Markdown.

Chạy (từ thư mục report/): uv run --with pypdfium2 python md/pdf2png.py
Hình PNG có sẵn được sao chép nguyên. Kết quả nằm ở report/md/figures/.
"""

import shutil
from pathlib import Path

import pypdfium2 as pdfium

SRC = Path("figures")
DST = Path("md/figures")
SCALE = 3  # 72 dpi × 3 = 216 dpi

DST.mkdir(parents=True, exist_ok=True)
for pdf in sorted(SRC.glob("*.pdf")):
    page = pdfium.PdfDocument(pdf)[0]
    page.render(scale=SCALE).to_pil().save(DST / f"{pdf.stem}.png")
for png in sorted(SRC.glob("*.png")):
    shutil.copy2(png, DST / png.name)
print(f"{len(list(DST.glob('*.png')))} hình -> {DST}")
