# 日本語解説をPDFへ変換する Makefile（Phase 1 / 複数レッスン対応）
# 必要ツール: pandoc, lualatex (TeX Live / MacTeX), make
#
#   make        … 全レッスンの PDF を生成
#   make 01     … 01-linear-algebra-intuition だけ生成
#   make 02     … 02-vectors-matrices-operations だけ生成
#   make 03     … 03-matrix-transformations だけ生成
#   make 04     … 04-calculus-for-ml だけ生成
#   make 05     … 05-chain-rule-and-autodiff だけ生成
#   make 06     … 06-probability-and-distributions だけ生成
#   make 07     … 07-bayes-theorem だけ生成
#   make 08     … 08-optimization だけ生成
#   make 09     … 09-information-theory だけ生成
#   make 10     … 10-dimensionality-reduction だけ生成
#   make 11     … 11-singular-value-decomposition だけ生成
#   make 12     … 12-tensor-operations だけ生成
#   make 13     … 13-numerical-stability だけ生成
#   make 14     … 14-norms-and-distances だけ生成
#   make 15     … 15-statistics-for-ml だけ生成
#   make 16     … 16-sampling-methods だけ生成
#   make 17     … 17-linear-systems だけ生成
#   make 18     … 18-convex-optimization だけ生成
#   make 19     … 19-complex-numbers だけ生成
#   make 20     … 20-fourier-transform だけ生成
#   make 21     … 21-graph-theory だけ生成
#   make 22     … 22-stochastic-processes だけ生成
#   make clean  … 生成物をすべて削除
#
# 日本語フォントは ltjsarticle が同梱の原ノ味フォントを自動で使うため、
# 追加のフォント設定なしで日本語が出力されます。
# 各レッスンの docs/ja.md を入力に、レッスン直下へ <slug>-ja.pdf を出力します。

PANDOC := pandoc
ENGINE := lualatex
HEADER := header.tex

# レッスン定義: <短縮ターゲット> → <レッスンディレクトリ> / <PDFファイル名>
LESSON_01 := 01-linear-algebra-intuition
LESSON_02 := 02-vectors-matrices-operations
LESSON_03 := 03-matrix-transformations
LESSON_04 := 04-calculus-for-ml
LESSON_05 := 05-chain-rule-and-autodiff
LESSON_06 := 06-probability-and-distributions
LESSON_07 := 07-bayes-theorem
LESSON_08 := 08-optimization
LESSON_09 := 09-information-theory
LESSON_10 := 10-dimensionality-reduction
LESSON_11 := 11-singular-value-decomposition
LESSON_12 := 12-tensor-operations
LESSON_13 := 13-numerical-stability
LESSON_14 := 14-norms-and-distances
LESSON_15 := 15-statistics-for-ml
LESSON_16 := 16-sampling-methods
LESSON_17 := 17-linear-systems
LESSON_18 := 18-convex-optimization
LESSON_19 := 19-complex-numbers
LESSON_20 := 20-fourier-transform
LESSON_21 := 21-graph-theory
LESSON_22 := 22-stochastic-processes

PDF_01 := $(LESSON_01)/linear-algebra-intuition-ja.pdf
PDF_02 := $(LESSON_02)/vectors-matrices-operations-ja.pdf
PDF_03 := $(LESSON_03)/matrix-transformations-ja.pdf
PDF_04 := $(LESSON_04)/calculus-for-ml-ja.pdf
PDF_05 := $(LESSON_05)/chain-rule-and-autodiff-ja.pdf
PDF_06 := $(LESSON_06)/probability-and-distributions-ja.pdf
PDF_07 := $(LESSON_07)/bayes-theorem-ja.pdf
PDF_08 := $(LESSON_08)/optimization-ja.pdf
PDF_09 := $(LESSON_09)/information-theory-ja.pdf
PDF_10 := $(LESSON_10)/dimensionality-reduction-ja.pdf
PDF_11 := $(LESSON_11)/singular-value-decomposition-ja.pdf
PDF_12 := $(LESSON_12)/tensor-operations-ja.pdf
PDF_13 := $(LESSON_13)/numerical-stability-ja.pdf
PDF_14 := $(LESSON_14)/norms-and-distances-ja.pdf
PDF_15 := $(LESSON_15)/statistics-for-ml-ja.pdf
PDF_16 := $(LESSON_16)/sampling-methods-ja.pdf
PDF_17 := $(LESSON_17)/linear-systems-ja.pdf
PDF_18 := $(LESSON_18)/convex-optimization-ja.pdf
PDF_19 := $(LESSON_19)/complex-numbers-ja.pdf
PDF_20 := $(LESSON_20)/fourier-transform-ja.pdf
PDF_21 := $(LESSON_21)/graph-theory-ja.pdf
PDF_22 := $(LESSON_22)/stochastic-processes-ja.pdf

ALL_PDFS := $(PDF_01) $(PDF_02) $(PDF_03) $(PDF_04) $(PDF_05) $(PDF_06) $(PDF_07) $(PDF_08) $(PDF_09) $(PDF_10) $(PDF_11) $(PDF_12) $(PDF_13) $(PDF_14) $(PDF_15) $(PDF_16) $(PDF_17) $(PDF_18) $(PDF_19) $(PDF_20) $(PDF_21) $(PDF_22)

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

.PHONY: all 01 02 03 04 05 06 07 08 09 10 11 12 13 14 15 16 17 18 19 20 21 22 clean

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
19: $(PDF_19)
20: $(PDF_20)
21: $(PDF_21)
22: $(PDF_22)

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

$(PDF_19): $(LESSON_19)/docs/ja.md $(HEADER)
	$(BUILD_PDF)

$(PDF_20): $(LESSON_20)/docs/ja.md $(HEADER)
	$(BUILD_PDF)

$(PDF_21): $(LESSON_21)/docs/ja.md $(HEADER)
	$(BUILD_PDF)

$(PDF_22): $(LESSON_22)/docs/ja.md $(HEADER)
	$(BUILD_PDF)

clean:
	rm -f $(ALL_PDFS)
