---
title: "品詞タグ付けと構文解析（POS Tagging & Parsing）"
subtitle: "Phase 5 · Lesson 07 — 文法が再び戻ってきた理由"
author: "AI Engineering from Scratch"
lang: ja
---

# 品詞タグ付けと構文解析（POS Tagging & Parsing）

> 文法は一時期まったく流行らなくなった。ところが、LLM パイプラインで構造化抽出を検証する必要が出てきた途端、もう一度必要になった。

**タイプ:** Build（自前で組む）
**言語:** Python
**前提:** Phase 5 · 01（テキスト処理）, Phase 2 · 14（ナイーブベイズ）
**所要:** 約 45 分

---

## 1. 何を解く問題か

Lesson 01 で「レンマ化には品詞情報が必要」と一度約束しました。

- `running` が動詞だと分からなければ、`run` には戻せない。
- `better` が形容詞だと分からなければ、`good` には戻せない。

この一文の裏には、実は **一つの大きなサブ分野** が隠れていました。

- **品詞タグ付け（POS tagging）** … 各トークンに文法カテゴリ（名詞、動詞、形容詞…）を貼る。
- **構文解析（Syntactic parsing）** … 文の木構造を復元する。どの語がどの語を修飾しているか、どの動詞がどの項を支配しているか。

古典 NLP の 20 年は、おおむねこの 2 つの精度向上に費やされたといっても過言ではありません。
そしてディープラーニング登場後、両者は「事前学習済み Transformer の上にトークン分類ヘッドを載せる」だけのタスクに **吸収** され、研究コミュニティはほぼ通り過ぎていきました。

ただし、**応用コミュニティは通り過ぎていません。**

- 構造化抽出パイプラインは今でも内部で POS と依存木を使っています。
- LLM が生成する JSON を「文法制約に従っているか」で検証する場面が増えています。
- QA システムはクエリを依存解析で分解。
- 機械翻訳の評価器は両言語の構文木の整合性を見る。

つまり「文法は古い」のではなく、**LLM 時代に再び必要になった** 道具です。
このレッスンは、タグセット → ベースライン → 「ここからは spaCy を呼ぶ」 という区切りまでをひと続きで通します。

---

## 2. 中心となる概念

### 2.1 POS タグ付け

各トークンに **文法カテゴリ** を 1 つ貼ります。代表的なタグセットは 2 つ。

| タグセット | 規模 | 特徴 |
|------------|------|------|
| Penn Treebank（PTB） | 36 タグ | 英語向け既定。`NN`（単数名詞）/ `NNS`（複数名詞）/ `NNP`（固有名詞）/ `VBD`（過去形動詞）/ `VBZ`（三単現）など細かい区別。 |
| Universal Dependencies（UD） | 17 タグ | 多言語共通の **粗いタグセット**。言語横断・ゼロショットの既定。 |

```
The/DET cats/NOUN were/AUX running/VERB at/ADP 3pm/NOUN ./PUNCT
```

### 2.2 構文解析

**Constituency parsing（句構造解析）** … 名詞句（NP）・動詞句（VP）・前置詞句（PP）が入れ子になる **木** を出力する。

**Dependency parsing（依存解析）** … 各語に 1 つだけ「head（主辞）」が決まる。出力は `(head, dependent, relation)` の三つ組の集合 = 木。

```
running は ROOT
cats は running の nsubj
were は running の aux
at は running の prep
3pm は at の pobj
```

2010 年代に **依存解析が主流** になった理由は、自由語順言語（日本語、ロシア語など）にもきれいに一般化できるから。

### 2.3 文構造の図解

下図は `The cats were running at 3pm .` の依存関係を、矢印（head → dependent）で可視化したものです。

```{=latex}
\begin{center}
\begin{tikzpicture}[
  word/.style={font=\small\ttfamily, align=center},
  posnode/.style={font=\tiny, anchor=north, gray},
  arr/.style={->, >=Stealth, thick, blue!70!black},
  rel/.style={font=\tiny, midway, fill=white, inner sep=1pt}
]
  \node[word] (the)     at (0.0, 0) {The};
  \node[word] (cats)    at (1.4, 0) {cats};
  \node[word] (were)    at (2.8, 0) {were};
  \node[word] (running) at (4.2, 0) {running};
  \node[word] (at)      at (5.7, 0) {at};
  \node[word] (pm)      at (7.0, 0) {3pm};
  \node[word] (dot)     at (8.4, 0) {.};

  \node[posnode] at (the.south)     {DET};
  \node[posnode] at (cats.south)    {NOUN};
  \node[posnode] at (were.south)    {AUX};
  \node[posnode] at (running.south) {VERB (ROOT)};
  \node[posnode] at (at.south)      {ADP};
  \node[posnode] at (pm.south)      {NOUN};
  \node[posnode] at (dot.south)     {PUNCT};

  \draw[arr] (cats.north)    .. controls +(0,1.0) and +(0,1.0) .. (the.north)
        node[rel] {det};
  \draw[arr] (running.north) .. controls +(0,1.4) and +(0,1.4) .. (cats.north)
        node[rel] {nsubj};
  \draw[arr] (running.north) .. controls +(0,1.0) and +(0,1.0) .. (were.north)
        node[rel] {aux};
  \draw[arr] (running.north) .. controls +(0,1.6) and +(0,1.6) .. (at.north)
        node[rel] {prep};
  \draw[arr] (at.north)      .. controls +(0,1.0) and +(0,1.0) .. (pm.north)
        node[rel] {pobj};
  \draw[arr] (running.north) .. controls +(0,1.8) and +(0,1.8) .. (dot.north)
        node[rel] {punct};
\end{tikzpicture}
\end{center}
```

`running` が **ROOT**（根）。そこから `cats`（主語）、`were`（助動詞）、`at`（前置詞）、`.`（句点）に矢印が伸び、さらに `at` から `3pm`（前置詞の目的語）へ枝が伸びる、という構造です。

---

## 3. Build It — 自前で組む

### 3.1 最頻タグ（Most-Frequent-Tag）ベースライン

「一番アホで一番効く」POS タガー。**各単語に対し、訓練データで一番多く出たタグを返す** だけ。

```python
from collections import Counter, defaultdict


def train_mft(train_examples):
    word_tag_counts = defaultdict(Counter)
    all_tags = Counter()
    for tokens, tags in train_examples:
        for token, tag in zip(tokens, tags):
            word_tag_counts[token.lower()][tag] += 1
            all_tags[tag] += 1
    word_best = {w: c.most_common(1)[0][0] for w, c in word_tag_counts.items()}
    default_tag = all_tags.most_common(1)[0][0]
    return word_best, default_tag


def predict_mft(tokens, word_best, default_tag):
    return [word_best.get(t.lower(), default_tag) for t in tokens]
```

Brown コーパス相当で **約 85% の正解率** が出ます。これより低いタガーは作る価値がない、という **下限値**。

### 3.2 Bigram HMM タガー

タグと単語の **同時確率** を分解してモデル化します。

$$
P(\vect{t}, \vect{w}) \;=\; \prod_{i=1}^{n} P(t_i \mid t_{i-1}) \cdot P(w_i \mid t_i)
$$

2 つの表が要ります。

- **遷移確率（transition）** $P(t_i \mid t_{i-1})$ … 前のタグからの遷移。
- **排出確率（emission）** $P(w_i \mid t_i)$ … タグから単語が出る確率。

両方をカウントから推定し、**ラプラス・スムージング** をかけ、**Viterbi 法**（タグ格子上の動的計画法）で最尤系列を復号します。

```python
import math


def train_hmm(train_examples, alpha=0.01):
    transitions = defaultdict(Counter)
    emissions = defaultdict(Counter)
    tags = set()
    vocab = set()

    for tokens, ts in train_examples:
        prev = "<BOS>"
        for token, tag in zip(tokens, ts):
            transitions[prev][tag] += 1
            emissions[tag][token.lower()] += 1
            tags.add(tag)
            vocab.add(token.lower())
            prev = tag
        transitions[prev]["<EOS>"] += 1

    return transitions, emissions, tags, vocab


def log_prob(table, given, key, smooth_denom, alpha):
    return math.log((table[given].get(key, 0) + alpha) / smooth_denom)


def viterbi(tokens, transitions, emissions, tags, vocab, alpha=0.01):
    tags_list = list(tags)
    n = len(tokens)
    V = [[0.0] * len(tags_list) for _ in range(n)]
    back = [[0] * len(tags_list) for _ in range(n)]

    for j, tag in enumerate(tags_list):
        em_denom = sum(emissions[tag].values()) + alpha * (len(vocab) + 1)
        tr_denom = sum(transitions["<BOS>"].values()) + alpha * (len(tags_list) + 1)
        tr = log_prob(transitions, "<BOS>", tag, tr_denom, alpha)
        em = log_prob(emissions, tag, tokens[0].lower(), em_denom, alpha)
        V[0][j] = tr + em
        back[0][j] = 0

    for i in range(1, n):
        for j, tag in enumerate(tags_list):
            em_denom = sum(emissions[tag].values()) + alpha * (len(vocab) + 1)
            em = log_prob(emissions, tag, tokens[i].lower(), em_denom, alpha)
            best_prev = 0
            best_score = -1e30
            for k, prev_tag in enumerate(tags_list):
                tr_denom = sum(transitions[prev_tag].values()) + alpha * (len(tags_list) + 1)
                tr = log_prob(transitions, prev_tag, tag, tr_denom, alpha)
                score = V[i - 1][k] + tr + em
                if score > best_score:
                    best_score = score
                    best_prev = k
            V[i][j] = best_score
            back[i][j] = best_prev

    last_best = max(range(len(tags_list)), key=lambda j: V[n - 1][j])
    path = [last_best]
    for i in range(n - 1, 0, -1):
        path.append(back[i][path[-1]])
    return [tags_list[j] for j in reversed(path)]
```

Brown コーパスで **約 93%**。85% → 93% への跳ね上がりの大半は **遷移確率の効き目** です。
モデルは「`DET NOUN` は頻出、`NOUN DET` は稀」のような構造を勝手に学びます。

### 3.3 なぜ現代のタガーはこれを超えるのか

遷移＋排出は **局所的すぎる** からです。
たとえば `saw` は

- 「I bought a saw」では **名詞（のこぎり）**
- 「I saw the movie」では **動詞（see の過去形）**

ですが、HMM は前のタグだけしか見ません。

ここに **任意の特徴量**（接尾辞、語形、前後の語そのもの、語自身）を混ぜられる **CRF** を入れると **約 97%** まで上がります。
BiLSTM-CRF や Transformer ならさらに **98%+** に到達します。

ただし **タスクの天井はアノテータ間の合意率**（約 97%）で決まっており、98% を超える数字は **テストセットの過学習** を疑うべきです。

### 3.4 依存解析の見取り図

依存解析をスクラッチで全部書くのは、入門レッスンの範囲を超えます（Jurafsky & Martin の教科書を読みましょう）。古典的に重要な 2 系統だけ押さえてください。

- **遷移ベース解析（transition-based）** … shift-reduce 型。トークンを読み、スタックに積み、reduce 操作で枝を作る。貪欲復号で **速い**。MaltParser が古典実装。ニューラル版は Chen & Manning (2014)。
- **グラフベース解析（graph-based）** … すべての head-dependent 辺にスコアをつけ、**最大全域木** を選ぶ（Eisner、Dozat-Manning biaffine）。遅いが精度は高い。

応用ワークの 99% は spaCy を呼ぶだけで済みます。

```python
import spacy

nlp = spacy.load("en_core_web_sm")
doc = nlp("The cats were running at 3pm.")
for token in doc:
    print(f"{token.text:10s} tag={token.tag_:5s} pos={token.pos_:6s} "
          f"dep={token.dep_:10s} head={token.head.text}")
```

```
The        tag=DT    pos=DET    dep=det        head=cats
cats       tag=NNS   pos=NOUN   dep=nsubj      head=running
were       tag=VBD   pos=AUX    dep=aux        head=running
running    tag=VBG   pos=VERB   dep=ROOT       head=running
at         tag=IN    pos=ADP    dep=prep       head=running
3pm        tag=NN    pos=NOUN   dep=pobj       head=at
.          tag=.     pos=PUNCT  dep=punct      head=running
```

`dep` 列を **下から上に** 読めば、文の文法構造がそのまま組み上がります。

---

## 4. Use It — 既存ライブラリで動かす

本番 NLP ライブラリは、POS と依存解析を **標準パイプラインの一部** として同梱しています。

| ライブラリ | 強み | 備考 |
|------------|------|------|
| **spaCy** | 速い・正確・トークナイズ＋NER＋レンマ化と統合 | `token.tag_`（PTB）、`token.pos_`（UD）、`token.dep_`。`en_core_web_sm`/`md`/`lg`/`trf`。 |
| **Stanford stanza** | CoreNLP 後継、60+ 言語で SOTA | 学術系で安心。 |
| **trankit** | Transformer ベース、UD で高精度 | 多言語 UD 用途。 |
| **NLTK** | `pos_tag` で動く、古い | 教育用には十分。 |

### 4.1 2026 年に POS / 依存解析がまだ大事な場面

- **レンマ化。** Lesson 01 で必須。常に必要。
- **LLM 出力の構造化検証。** 「主語と動詞が一致しているか」「必要な修飾語があるか」などを文法制約として検証。
- **アスペクトベース感情分析。** 依存関係から「どの形容詞がどの名詞を修飾しているか」が直接出る。
- **クエリ理解。** 「Wes Anderson 監督で Bill Murray が出演する映画」を依存解析で構造化制約に分解。
- **言語横断転移。** UD のタグと依存関係は言語非依存。新言語の構造解析がゼロショットで動く。
- **低計算量パイプライン。** Transformer を載せられない環境では、POS + 依存解析 + ガゼッタの組み合わせが驚くほど通用する。

---

## 5. Ship It — 残しておくスキル

`outputs/skill-grammar-pipeline.md` に保存しておくと、構造化抽出案件に応用できます。

```markdown
---
name: grammar-pipeline
description: 下流 NLP タスク向けに POS + 依存解析パイプラインを設計する。
version: 1.0.0
phase: 5
lesson: 07
tags: [nlp, pos, parsing]
---

下流タスク（情報抽出・書き換え検証・クエリ分解・レンマ化）を受け取り、以下を出力する:

1. タグセット。英語専用レガシーなら PTB、多言語/言語横断なら UD。
2. ライブラリ選定（spaCy / stanza / trankit）と具体的なモデル ID。
3. 統合パターン（3-5 行で `.pos_`, `.dep_`, `.head` を読むコード）。
4. テストすべき失敗モード。名詞/動詞曖昧性（`saw`, `book`, `can`）と PP-attachment が古典の罠。
   20 件出力して目で確認すること。

自前パーサ実装の提案は拒否する（研究プロジェクトであり応用タスクではない）。
POS タグを大文字小文字を分けて受け取らないパイプラインは脆弱と指摘する。
```

---

## 6. 練習問題

1. **Easy:** NLTK の Brown サブセットで最頻タグタガーを学習し、ホールドアウトで約 85% を確認。
2. **Medium:** Bigram HMM を学習し、タグごとの precision / recall を報告。最も混同されるタグペアはどれか考察。
3. **Hard:** spaCy の依存解析で「主語-動詞-目的語」三つ組を 1000 文から抽出。50 件を手でラベル付けして評価。失敗パターン（受動態、等位接続、省略主語）を文書化。

---

## 7. 用語集

| 用語 | よく語られる説明 | 実際の意味 |
|------|-----------------|-----------|
| POS タグ | 単語の種類 | 文法カテゴリ。PTB は 36 個、UD は 17 個。 |
| Penn Treebank | 標準タグセット | 英語向け。動詞時制と名詞数を細かく区別。 |
| Universal Dependencies | 多言語タグセット | PTB より粗いが言語非依存。多言語の既定。 |
| Dependency parse | 文の木 | 各語に 1 つ head、各辺に文法関係。 |
| Viterbi | 動的計画法 | 排出と遷移を与え、最尤タグ列を求める。 |

---

## 8. さらに学ぶ

- **Jurafsky & Martin** — *Speech and Language Processing*, Chap. 8 & 18。POS と構文解析の正典。
- **Universal Dependencies project** — 多言語タグセット・ツリーバンクの本家。
- **spaCy linguistic features guide** — `Token` の全属性のリファレンス。
- **Chen & Manning (2014).** *A Fast and Accurate Dependency Parser using Neural Networks* — ニューラル依存解析をメインストリームに引き上げた論文。
