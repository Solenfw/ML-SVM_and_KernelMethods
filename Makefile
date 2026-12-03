# Demo chạy code của dự án: `make demo` chạy lần lượt A → C → D.
# Mọi bước chạy trong bản sao build/demo, nên CSV và hình trong experiments/, data/, report/figures/
# (đã dùng trong báo cáo) không bị ghi đè. Cần uv; các gói thiếu trong pyproject được thêm bằng --with.
#   make demo        chạy toàn bộ (C4 vẽ lại từ CSV, C5 rút gọn)
#   make demo-full   như trên nhưng chạy lại đầy đủ C4 (~5 phút) và C5 (3 lần, timeout 300 s)
#   make figures     mở thư mục hình và ảnh overlay của bản demo
#   make clean-demo  xóa build/demo

ROOT := $(CURDIR)
DEMO := build/demo
UV = uv run --project $(ROOT) --with pandas --with opencv-python-headless --with scikit-image --with pytest
# In lệnh ngắn gọn ra màn hình, ẩn phần uv run phía trước.
run = @printf '\033[2m$$ %s\033[0m\n' "$(1)"; cd $(DEMO) && $(UV) $(1)

# Ẩn cảnh báo của thư viện để màn hình demo gọn.
export PYTHONWARNINGS = ignore
export OPENCV_LOG_LEVEL = ERROR

C4_ARGS ?= --plot-only
C5_ARGS ?= --repeats 1 --timeout 30

step = @printf '\n\033[1;33m==== %s ====\033[0m\n' "$(1)"

demo: demo-setup test a1a3 a4 c1c3 c4 c5 rice
	$(call step,Xong. Kết quả nằm trong $(DEMO)/ — chạy 'make figures' để mở hình)

demo-full:
	$(MAKE) demo C4_ARGS= C5_ARGS="--repeats 3 --timeout 300"

demo-setup:
	$(call step,Chuẩn bị bản sao $(DEMO))
	@mkdir -p $(DEMO)/data $(DEMO)/report/figures
	@rsync -a --delete --exclude .claude svmlib experiments rice tests $(DEMO)/
	@rsync -a data/metadata.csv data/raw data/features.csv $(DEMO)/data/

test:
	$(call step,A4 · 48 test đối chiếu svmlib với LIBSVM)
	$(call run,python -m pytest -q tests)

a1a3:
	$(call step,A1 + A3 · Hội tụ SMO · multiclass · Platt scaling)
	$(call run,python experiments/generate_a1_a3_figures.py)

a4:
	$(call step,A4 · Bảng sai lệch svmlib so với LIBSVM)
	$(call run,python experiments/a4_report_table.py)

c1c3:
	$(call step,C1–C3 · Kiểm tra đáp án giải tay)
	$(call run,python experiments/c1_c3_check.py)

c4:
	$(call step,C4 · Ảnh hưởng của C và gamma · leave-one-out bound)
	$(call run,python experiments/c4_C_gamma.py $(C4_ARGS))

# Accelerate (BLAS của numpy trên macOS) chạy đa luồng làm process con fork() của C5 bị crash
# từ n = 3.000; giới hạn 1 luồng thì chạy bình thường.
c5: export VECLIB_MAXIMUM_THREADS = 1
c5:
	$(call step,C5 · Tốc độ SMO và DCD với linear kernel)
	$(call run,python experiments/c5_timing.py $(C5_ARGS))

# segment.py và features.py ghi đè data/features.csv của bản sao bằng các ảnh có trong data/raw;
# bước train dùng lại bộ feature đầy đủ 7.871 hạt của báo cáo.
rice:
	$(call step,D · Tách hạt gạo từ ảnh)
	$(call run,python rice/segment.py)
	$(call step,D · Trích 37 feature cho mỗi hạt)
	$(call run,python rice/features.py)
	$(call step,D · Train và đánh giá trên 7.871 hạt · LOGO CV theo phiên chụp)
	@cp data/features.csv $(DEMO)/data/features.csv
	$(call run,python rice/train_eval.py)

figures:
	open $(DEMO)/report/figures $(DEMO)/data/overlays

clean-demo:
	rm -rf $(DEMO)

.PHONY: demo demo-full demo-setup test a1a3 a4 c1c3 c4 c5 rice figures clean-demo
