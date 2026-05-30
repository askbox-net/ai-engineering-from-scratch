# 日本語解説をPDFへ変換する Makefile（Phase 5 / NLP Foundations to Advanced）
# 必要ツール: pandoc, lualatex (TeX Live / MacTeX), make
#
#   make        … 全レッスンの PDF を生成
#   make 01     … 01-text-processing だけ生成
#   make 02     … 02-bag-of-words-tfidf だけ生成
#   make clean  … 生成物をすべて削除

PANDOC := pandoc
ENGINE := lualatex
HEADER := header.tex

# レッスン定義
LESSON_01 := 01-text-processing
LESSON_02 := 02-bag-of-words-tfidf
LESSON_03 := 03-word-embeddings-word2vec
LESSON_04 := 04-glove-fasttext-subword
LESSON_05 := 05-sentiment-analysis
LESSON_06 := 06-named-entity-recognition
LESSON_07 := 07-pos-tagging-parsing
LESSON_08 := 08-cnns-rnns-for-text
LESSON_09 := 09-sequence-to-sequence
LESSON_10 := 10-attention-mechanism
LESSON_11 := 11-machine-translation
LESSON_12 := 12-text-summarization
LESSON_13 := 13-question-answering
LESSON_14 := 14-information-retrieval-search
LESSON_15 := 15-topic-modeling
LESSON_16 := 16-text-generation-pre-transformer
LESSON_17 := 17-chatbots-rule-to-neural
LESSON_18 := 18-multilingual-nlp
LESSON_19 := 19-subword-tokenization
LESSON_20 := 20-structured-outputs-constrained-decoding
LESSON_21 := 21-nli-textual-entailment
LESSON_22 := 22-embedding-models-deep-dive
LESSON_23 := 23-chunking-strategies-rag
LESSON_24 := 24-coreference-resolution
LESSON_25 := 25-entity-linking
LESSON_26 := 26-relation-extraction-kg
LESSON_27 := 27-llm-evaluation-frameworks
LESSON_28 := 28-long-context-evaluation
LESSON_29 := 29-dialogue-state-tracking

PDF_01 := $(LESSON_01)/text-processing-ja.pdf
PDF_02 := $(LESSON_02)/bag-of-words-tfidf-ja.pdf
PDF_03 := $(LESSON_03)/word-embeddings-word2vec-ja.pdf
PDF_04 := $(LESSON_04)/glove-fasttext-subword-ja.pdf
PDF_05 := $(LESSON_05)/sentiment-analysis-ja.pdf
PDF_06 := $(LESSON_06)/named-entity-recognition-ja.pdf
PDF_07 := $(LESSON_07)/pos-tagging-parsing-ja.pdf
PDF_08 := $(LESSON_08)/cnns-rnns-for-text-ja.pdf
PDF_09 := $(LESSON_09)/sequence-to-sequence-ja.pdf
PDF_10 := $(LESSON_10)/attention-mechanism-ja.pdf
PDF_11 := $(LESSON_11)/machine-translation-ja.pdf
PDF_12 := $(LESSON_12)/text-summarization-ja.pdf
PDF_13 := $(LESSON_13)/question-answering-ja.pdf
PDF_14 := $(LESSON_14)/information-retrieval-search-ja.pdf
PDF_15 := $(LESSON_15)/topic-modeling-ja.pdf
PDF_16 := $(LESSON_16)/text-generation-pre-transformer-ja.pdf
PDF_17 := $(LESSON_17)/chatbots-rule-to-neural-ja.pdf
PDF_18 := $(LESSON_18)/multilingual-nlp-ja.pdf
PDF_19 := $(LESSON_19)/subword-tokenization-ja.pdf
PDF_20 := $(LESSON_20)/structured-outputs-constrained-decoding-ja.pdf
PDF_21 := $(LESSON_21)/nli-textual-entailment-ja.pdf
PDF_22 := $(LESSON_22)/embedding-models-deep-dive-ja.pdf
PDF_23 := $(LESSON_23)/chunking-strategies-rag-ja.pdf
PDF_24 := $(LESSON_24)/coreference-resolution-ja.pdf
PDF_25 := $(LESSON_25)/entity-linking-ja.pdf
PDF_26 := $(LESSON_26)/relation-extraction-kg-ja.pdf
PDF_27 := $(LESSON_27)/llm-evaluation-frameworks-ja.pdf
PDF_28 := $(LESSON_28)/long-context-evaluation-ja.pdf
PDF_29 := $(LESSON_29)/dialogue-state-tracking-ja.pdf

ALL_PDFS := $(PDF_01) $(PDF_02) $(PDF_03) $(PDF_04) $(PDF_05) $(PDF_06) $(PDF_07) $(PDF_08) $(PDF_09) $(PDF_10) $(PDF_11) $(PDF_12) $(PDF_13) $(PDF_14) $(PDF_15) $(PDF_16) $(PDF_17) $(PDF_18) $(PDF_19) $(PDF_20) $(PDF_21) $(PDF_22) $(PDF_23) $(PDF_24) $(PDF_25) $(PDF_26) $(PDF_27) $(PDF_28) $(PDF_29)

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

.PHONY: all 01 02 03 04 05 06 07 08 09 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 clean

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
29: $(PDF_29)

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

$(PDF_29): $(LESSON_29)/docs/ja.md $(HEADER)
	$(BUILD_PDF)

clean:
	rm -f $(ALL_PDFS)
