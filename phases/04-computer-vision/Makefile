# 日本語解説をPDFへ変換する Makefile（Phase 4 / Computer Vision）
# 必要ツール: pandoc, lualatex (TeX Live / MacTeX), make
#
#   make        … 全レッスンの PDF を生成
#   make 01     … 01-image-fundamentals だけ生成
#   make 02     … 02-convolutions-from-scratch だけ生成
#   make clean  … 生成物をすべて削除
#
# 日本語フォントは ltjsarticle が同梱の原ノ味フォントを自動で使うため、
# 追加のフォント設定なしで日本語が出力されます。
# 各レッスンの docs/ja.md を入力に、レッスン直下へ <slug>-ja.pdf を出力します。

PANDOC := pandoc
ENGINE := lualatex
HEADER := header.tex

# レッスン定義
LESSON_01 := 01-image-fundamentals
LESSON_02 := 02-convolutions-from-scratch
LESSON_03 := 03-cnns-lenet-to-resnet
LESSON_04 := 04-image-classification
LESSON_05 := 05-transfer-learning
LESSON_06 := 06-object-detection-yolo
LESSON_07 := 07-semantic-segmentation-unet
LESSON_08 := 08-instance-segmentation-mask-rcnn
LESSON_09 := 09-image-generation-gans
LESSON_10 := 10-image-generation-diffusion
LESSON_11 := 11-stable-diffusion
LESSON_12 := 12-video-understanding
LESSON_13 := 13-3d-vision-nerf
LESSON_14 := 14-vision-transformers
LESSON_15 := 15-real-time-edge
LESSON_16 := 16-vision-pipeline-capstone
LESSON_17 := 17-self-supervised-vision
LESSON_18 := 18-open-vocab-clip
LESSON_19 := 19-ocr-document-understanding
LESSON_20 := 20-image-retrieval-metric
LESSON_21 := 21-keypoint-pose
LESSON_22 := 22-3d-gaussian-splatting
LESSON_23 := 23-diffusion-transformers-rectified-flow
LESSON_24 := 24-sam3-open-vocab-segmentation
LESSON_25 := 25-vision-language-models
LESSON_26 := 26-monocular-depth
LESSON_27 := 27-multi-object-tracking
LESSON_28 := 28-world-models-video-diffusion

PDF_01 := $(LESSON_01)/image-fundamentals-ja.pdf
PDF_02 := $(LESSON_02)/convolutions-from-scratch-ja.pdf
PDF_03 := $(LESSON_03)/cnns-lenet-to-resnet-ja.pdf
PDF_04 := $(LESSON_04)/image-classification-ja.pdf
PDF_05 := $(LESSON_05)/transfer-learning-ja.pdf
PDF_06 := $(LESSON_06)/object-detection-yolo-ja.pdf
PDF_07 := $(LESSON_07)/semantic-segmentation-unet-ja.pdf
PDF_08 := $(LESSON_08)/instance-segmentation-mask-rcnn-ja.pdf
PDF_09 := $(LESSON_09)/image-generation-gans-ja.pdf
PDF_10 := $(LESSON_10)/image-generation-diffusion-ja.pdf
PDF_11 := $(LESSON_11)/stable-diffusion-ja.pdf
PDF_12 := $(LESSON_12)/video-understanding-ja.pdf
PDF_13 := $(LESSON_13)/3d-vision-nerf-ja.pdf
PDF_14 := $(LESSON_14)/vision-transformers-ja.pdf
PDF_15 := $(LESSON_15)/real-time-edge-ja.pdf
PDF_16 := $(LESSON_16)/vision-pipeline-capstone-ja.pdf
PDF_17 := $(LESSON_17)/self-supervised-vision-ja.pdf
PDF_18 := $(LESSON_18)/open-vocab-clip-ja.pdf
PDF_19 := $(LESSON_19)/ocr-document-understanding-ja.pdf
PDF_20 := $(LESSON_20)/image-retrieval-metric-ja.pdf
PDF_21 := $(LESSON_21)/keypoint-pose-ja.pdf
PDF_22 := $(LESSON_22)/3d-gaussian-splatting-ja.pdf
PDF_23 := $(LESSON_23)/diffusion-transformers-rectified-flow-ja.pdf
PDF_24 := $(LESSON_24)/sam3-open-vocab-segmentation-ja.pdf
PDF_25 := $(LESSON_25)/vision-language-models-ja.pdf
PDF_26 := $(LESSON_26)/monocular-depth-ja.pdf
PDF_27 := $(LESSON_27)/multi-object-tracking-ja.pdf
PDF_28 := $(LESSON_28)/world-models-video-diffusion-ja.pdf

ALL_PDFS := $(PDF_01) $(PDF_02) $(PDF_03) $(PDF_04) $(PDF_05) $(PDF_06) $(PDF_07) $(PDF_08) $(PDF_09) $(PDF_10) $(PDF_11) $(PDF_12) $(PDF_13) $(PDF_14) $(PDF_15) $(PDF_16) $(PDF_17) $(PDF_18) $(PDF_19) $(PDF_20) $(PDF_21) $(PDF_22) $(PDF_23) $(PDF_24) $(PDF_25) $(PDF_26) $(PDF_27) $(PDF_28)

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

.PHONY: all 01 02 03 04 05 06 07 08 09 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 clean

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
23: $(PDF_23)
24: $(PDF_24)
25: $(PDF_25)
26: $(PDF_26)
27: $(PDF_27)
28: $(PDF_28)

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

$(PDF_23): $(LESSON_23)/docs/ja.md $(HEADER)
	$(BUILD_PDF)

$(PDF_24): $(LESSON_24)/docs/ja.md $(HEADER)
	$(BUILD_PDF)

$(PDF_25): $(LESSON_25)/docs/ja.md $(HEADER)
	$(BUILD_PDF)

$(PDF_26): $(LESSON_26)/docs/ja.md $(HEADER)
	$(BUILD_PDF)

$(PDF_27): $(LESSON_27)/docs/ja.md $(HEADER)
	$(BUILD_PDF)

$(PDF_28): $(LESSON_28)/docs/ja.md $(HEADER)
	$(BUILD_PDF)

clean:
	rm -f $(ALL_PDFS)
