# Biên dịch báo cáo: `make` (tạo main.pdf), `make clean` (xóa file tạm).
# TeX Live trên macOS nằm ở /Library/TeX/texbin; đổi TEXBIN nếu máy khác.
TEXBIN ?= /Library/TeX/texbin

TEX = $(TEXBIN)/xelatex -interaction=nonstopmode -halt-on-error -file-line-error
BIBTEX = $(TEXBIN)/bibtex

main.pdf: main.tex notation.tex refs.bib $(wildcard sections/*.tex) $(wildcard figures/*)
	$(TEX) main
	$(BIBTEX) main
	$(TEX) main
	$(TEX) main

# Bản Markdown: `make md` -> md/main.md + md/figures/*.png.
# Cần: pandoc (`brew install pandoc`), uv, và main.aux từ một lần `make` trước đó
# (số mục/định lý/hình/bảng được lấy từ đây). Chuyển đổi chạy trên một bản sao tạm của
# thư mục báo cáo, nên các file .tex không bị sửa.
MDTMP = $(TMPDIR)/report-md

md:
	@test -f main.aux || { echo "Thiếu main.aux: chạy 'make' trước."; exit 1; }
	uv run --no-project --with pypdfium2 --with pillow python md/pdf2png.py
	rm -rf $(MDTMP) && mkdir -p $(MDTMP)
	cp -R main.tex main.aux notation.tex refs.bib sections md $(MDTMP)/
	# pandoc không đọc được \multicolumn{n}{@{}l} và \cmidrule(..){..}: đơn giản hóa trong bản sao
	sed -i '' -e 's/\\multicolumn{\([0-9]*\)}{@{}\([lcr]\)}/\\multicolumn{\1}{\2}/g' \
	          -e 's/\\cmidrule([a-z]*){[0-9]*-[0-9]*}//g' $(MDTMP)/sections/*.tex
	cd $(MDTMP) && pandoc md/macros.tex main.tex -f latex -t commonmark_x \
	    --citeproc --bibliography=refs.bib -M reference-section-title="Tài liệu tham khảo" \
	    --lua-filter=md/filter.lua -s -o $(CURDIR)/md/main.md
	rm -rf $(MDTMP)
	@echo "-> md/main.md"

clean:
	rm -f *.aux *.bbl *.blg *.log *.out *.toc *.lof *.lot *.synctex.gz sections/*.aux

.PHONY: clean md
