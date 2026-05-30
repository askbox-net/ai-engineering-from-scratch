# 日本語解説をPDFへ変換する Makefile（Phase 2 / 複数レッスン対応）
# 必要ツール: pandoc, lualatex (TeX Live / MacTeX), make
#
#   make        … 全レッスンの PDF を生成
#   make 01     … 01-what-is-machine-learning だけ生成
#   make 02     … 02-linear-regression だけ生成
#   make 03     … 03-logistic-regression だけ生成
#   make 04     … 04-decision-trees だけ生成
#   make 05     … 05-support-vector-machines だけ生成
#   make 06     … 06-knn-and-distances だけ生成
#   make 07     … 07-unsupervised-learning だけ生成
#   make 08     … 08-feature-engineering だけ生成
#   make 09     … 09-model-evaluation だけ生成
#   make 10     … 10-bias-variance だけ生成
#   make 11     … 11-ensemble-methods だけ生成
#   make 12     … 12-hyperparameter-tuning だけ生成
#   make 13     … 13-ml-pipelines だけ生成
#   make 14     … 14-naive-bayes だけ生成
#   make 15     … 15-time-series だけ生成
#   make 16     … 16-anomaly-detection だけ生成
#   make 17     … 17-imbalanced-data だけ生成
#   make 18     … 18-feature-selection だけ生成
#   make clean  … 生成物をすべて削除
#
# 日本語フォントは ltjsarticle が同梱の原ノ味フォントを自動で使うため、
# 追加のフォント設定なしで日本語が出力されます。
# 各レッスンの docs/ja.md を入力に、レッスン直下へ <slug>-ja.pdf を出力します。

PANDOC := pandoc
ENGINE := lualatex
HEADER := header.tex

# レッスン定義: <短縮ターゲット> → <レッスンディレクトリ> / <PDFファイル名>
LESSON_01 := 01-what-is-machine-learning
LESSON_02 := 02-linear-regression
LESSON_03 := 03-logistic-regression
LESSON_04 := 04-decision-trees
LESSON_05 := 05-support-vector-machines
LESSON_06 := 06-knn-and-distances
LESSON_07 := 07-unsupervised-learning
LESSON_08 := 08-feature-engineering
LESSON_09 := 09-model-evaluation
LESSON_10 := 10-bias-variance
LESSON_11 := 11-ensemble-methods
LESSON_12 := 12-hyperparameter-tuning
LESSON_13 := 13-ml-pipelines
LESSON_14 := 14-naive-bayes
LESSON_15 := 15-time-series
LESSON_16 := 16-anomaly-detection
LESSON_17 := 17-imbalanced-data
LESSON_18 := 18-feature-selection

PDF_01 := $(LESSON_01)/what-is-machine-learning-ja.pdf
PDF_02 := $(LESSON_02)/linear-regression-ja.pdf
PDF_03 := $(LESSON_03)/logistic-regression-ja.pdf
PDF_04 := $(LESSON_04)/decision-trees-ja.pdf
PDF_05 := $(LESSON_05)/support-vector-machines-ja.pdf
PDF_06 := $(LESSON_06)/knn-and-distances-ja.pdf
PDF_07 := $(LESSON_07)/unsupervised-learning-ja.pdf
PDF_08 := $(LESSON_08)/feature-engineering-ja.pdf
PDF_09 := $(LESSON_09)/model-evaluation-ja.pdf
PDF_10 := $(LESSON_10)/bias-variance-ja.pdf
PDF_11 := $(LESSON_11)/ensemble-methods-ja.pdf
PDF_12 := $(LESSON_12)/hyperparameter-tuning-ja.pdf
PDF_13 := $(LESSON_13)/ml-pipelines-ja.pdf
PDF_14 := $(LESSON_14)/naive-bayes-ja.pdf
PDF_15 := $(LESSON_15)/time-series-ja.pdf
PDF_16 := $(LESSON_16)/anomaly-detection-ja.pdf
PDF_17 := $(LESSON_17)/imbalanced-data-ja.pdf
PDF_18 := $(LESSON_18)/feature-selection-ja.pdf

ALL_PDFS := $(PDF_01) $(PDF_02) $(PDF_03) $(PDF_04) $(PDF_05) $(PDF_06) $(PDF_07) $(PDF_08) $(PDF_09) $(PDF_10) $(PDF_11) $(PDF_12) $(PDF_13) $(PDF_14) $(PDF_15) $(PDF_16) $(PDF_17) $(PDF_18)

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

# 共通のビルド手順（$< = 入力 ja.md, $@ = 出力 PDF）
define BUILD_PDF
	@command -v $(PANDOC) >/dev/null 2>&1 || { echo "error: pandoc が見つかりません"; exit 1; }
	@command -v $(ENGINE) >/dev/null 2>&1 || { echo "error: $(ENGINE) が見つかりません (MacTeX/TeX Live を入れてください)"; exit 1; }
	$(PANDOC) $< $(PANDOC_FLAGS) --output=$@
	@echo "生成しました: $@"
endef

.PHONY: all 01 02 03 04 05 06 07 08 09 10 11 12 13 14 15 16 17 18 clean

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
14: $(PDF_14)
15: $(PDF_15)
16: $(PDF_16)
17: $(PDF_17)
18: $(PDF_18)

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

$(PDF_14): $(LESSON_14)/docs/ja.md $(HEADER)
	$(BUILD_PDF)

$(PDF_15): $(LESSON_15)/docs/ja.md $(HEADER)
	$(BUILD_PDF)

$(PDF_16): $(LESSON_16)/docs/ja.md $(HEADER)
	$(BUILD_PDF)

$(PDF_17): $(LESSON_17)/docs/ja.md $(HEADER)
	$(BUILD_PDF)

$(PDF_18): $(LESSON_18)/docs/ja.md $(HEADER)
	$(BUILD_PDF)

clean:
	rm -f $(ALL_PDFS)
