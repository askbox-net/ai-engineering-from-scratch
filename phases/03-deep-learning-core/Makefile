# 日本語解説をPDFへ変換する Makefile（Phase 3 / 複数レッスン対応）
# 必要ツール: pandoc, lualatex (TeX Live / MacTeX), make
#
#   make        … 全レッスンの PDF を生成
#   make 01     … 01-the-perceptron だけ生成
#   make 02     … 02-multi-layer-networks だけ生成
#   make clean  … 生成物をすべて削除
#
# 日本語フォントは ltjsarticle が同梱の原ノ味フォントを自動で使うため、
# 追加のフォント設定なしで日本語が出力されます。
# 各レッスンの docs/ja.md を入力に、レッスン直下へ <slug>-ja.pdf を出力します。

PANDOC := pandoc
ENGINE := lualatex
HEADER := header.tex

# レッスン定義
LESSON_01 := 01-the-perceptron
LESSON_02 := 02-multi-layer-networks
LESSON_03 := 03-backpropagation
LESSON_04 := 04-activation-functions
LESSON_05 := 05-loss-functions
LESSON_06 := 06-optimizers
LESSON_07 := 07-regularization
LESSON_08 := 08-weight-initialization
LESSON_09 := 09-learning-rate-schedules
LESSON_10 := 10-mini-framework
LESSON_11 := 11-intro-to-pytorch
LESSON_12 := 12-intro-to-jax
LESSON_13 := 13-debugging-neural-networks

PDF_01 := $(LESSON_01)/the-perceptron-ja.pdf
PDF_02 := $(LESSON_02)/multi-layer-networks-ja.pdf
PDF_03 := $(LESSON_03)/backpropagation-ja.pdf
PDF_04 := $(LESSON_04)/activation-functions-ja.pdf
PDF_05 := $(LESSON_05)/loss-functions-ja.pdf
PDF_06 := $(LESSON_06)/optimizers-ja.pdf
PDF_07 := $(LESSON_07)/regularization-ja.pdf
PDF_08 := $(LESSON_08)/weight-initialization-ja.pdf
PDF_09 := $(LESSON_09)/learning-rate-schedules-ja.pdf
PDF_10 := $(LESSON_10)/mini-framework-ja.pdf
PDF_11 := $(LESSON_11)/intro-to-pytorch-ja.pdf
PDF_12 := $(LESSON_12)/intro-to-jax-ja.pdf
PDF_13 := $(LESSON_13)/debugging-neural-networks-ja.pdf

ALL_PDFS := $(PDF_01) $(PDF_02) $(PDF_03) $(PDF_04) $(PDF_05) $(PDF_06) $(PDF_07) $(PDF_08) $(PDF_09) $(PDF_10) $(PDF_11) $(PDF_12) $(PDF_13)

PANDOC_FLAGS := \
	--from=markdown \
	--pdf-engine=$(ENGINE) \
	--include-in-header=$(HEADER) \
	--variable=documentclass:ltjsarticle \
	--variable=geometry:margin=25mm \
	--variable=linkcolor:blue \
	--variable=urlcolor:blue \
	--syntax-highlighting=tango \
	--toc \
	--toc-depth=2 \
	--number-sections

define BUILD_PDF
	@command -v $(PANDOC) >/dev/null 2>&1 || { echo "error: pandoc が見つかりません"; exit 1; }
	@command -v $(ENGINE) >/dev/null 2>&1 || { echo "error: $(ENGINE) が見つかりません"; exit 1; }
	$(PANDOC) $< $(PANDOC_FLAGS) --output=$@
	@echo "生成しました: $@"
endef

.PHONY: all 01 02 03 04 05 06 07 08 09 10 11 12 13 clean

all: $(ALL_PDFS)

01: $(PDF_01)
02: $(PDF_02)
03: $(PDF_03)
04: $(PDF_04)
05: $(PDF_05)
06: $(PDF_06)
07: $(PDF_07)
08: $(PDF_08)
09: $(PDF_09)
10: $(PDF_10)
11: $(PDF_11)
12: $(PDF_12)
13: $(PDF_13)

$(PDF_01): $(LESSON_01)/docs/ja.md $(HEADER)
	$(BUILD_PDF)

$(PDF_02): $(LESSON_02)/docs/ja.md $(HEADER)
	$(BUILD_PDF)

$(PDF_03): $(LESSON_03)/docs/ja.md $(HEADER)
	$(BUILD_PDF)

$(PDF_04): $(LESSON_04)/docs/ja.md $(HEADER)
	$(BUILD_PDF)

$(PDF_05): $(LESSON_05)/docs/ja.md $(HEADER)
	$(BUILD_PDF)

$(PDF_06): $(LESSON_06)/docs/ja.md $(HEADER)
	$(BUILD_PDF)

$(PDF_07): $(LESSON_07)/docs/ja.md $(HEADER)
	$(BUILD_PDF)

$(PDF_08): $(LESSON_08)/docs/ja.md $(HEADER)
	$(BUILD_PDF)

$(PDF_09): $(LESSON_09)/docs/ja.md $(HEADER)
	$(BUILD_PDF)

$(PDF_10): $(LESSON_10)/docs/ja.md $(HEADER)
	$(BUILD_PDF)

$(PDF_11): $(LESSON_11)/docs/ja.md $(HEADER)
	$(BUILD_PDF)

$(PDF_12): $(LESSON_12)/docs/ja.md $(HEADER)
	$(BUILD_PDF)

$(PDF_13): $(LESSON_13)/docs/ja.md $(HEADER)
	$(BUILD_PDF)

clean:
	rm -f $(ALL_PDFS)
