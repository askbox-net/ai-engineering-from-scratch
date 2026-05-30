---
title: "テキスト処理 — トークン化・ステミング・レンマ化"
subtitle: "言語は連続。モデルは離散。前処理がその橋"
author: "AI Engineering from Scratch — Phase 5 / Lesson 01"
lang: ja
---

# はじめに — 「The cats were running」をモデルが読めない理由

モデルは "The cats were running." を読めません。**読むのは整数**です。

あらゆる NLP システムは同じ 3 つの問いから始まります：

1. **単語はどこで始まるか**（トークン化）
2. **単語の根は何か**（ステミング）
3. **`run`・`running`・`ran` を**いつ同じものとして扱い、いつ別物として扱うか**（レンマ化）

トークン化を間違えればモデルはゴミから学ぶ。`don't` を 1 トークンとして扱う tokenizer と `do n't` で 2 トークンに分ける tokenizer では訓練分布が割れる。ステマーが `organization` と `organ` を同じステムに潰せばトピックモデリングが死ぬ。レンマタイザーが POS 文脈を必要とするのに渡さなければ、動詞が名詞として扱われる。

本レッスンでは 3 つの前処理プリミティブをゼロから作り、NLTK と spaCy が同じ仕事をどうしているかを示してトレードオフを見せます。

ゴールは次の4つです。

- **3 つの操作**（トークン化・ステミング・レンマ化）の役割と失敗モードを区別
- **正規表現トークナイザ**を 1 行で実装、エッジケースを把握
- **Porter ステマーの step 1a** を実装、ルール順序が結果を決めることを理解
- **NLTK と spaCy** の本番版を使い、いつどちらを選ぶかを判断

---

# 1. 3 つの操作 — 仕事と失敗モード

| 操作 | 仕事 | 失敗モード |
|---|---|---|
| **トークン化** | 文字列をトークンに分割 | 「トークン」の粒度はタスク次第（単語 / サブワード / 文字） |
| **ステミング** | ルールで接尾辞を切り落とす | 速い・aggressive・愚か。`organization → organ` のような誤統合 |
| **レンマ化** | 文法知識で辞書形に還元 | 遅い・正確、POS 文脈が必要、`ran → run`・`better → good` |

**経験則**：

- 速度重視・ノイズ許容（検索インデックス、粗い分類）→ **ステム**
- 意味重視（QA・セマンティック検索・ユーザに見せるもの）→ **レンマ化**

---

# 2. 3 段階パイプラインの視覚化

```{=latex}
\begin{center}
\begin{tikzpicture}[scale=0.85, font=\scriptsize,
  inputbox/.style={draw, rounded corners=2pt, fill=blue!10, minimum height=10mm, minimum width=50mm, font=\small, align=center},
  stepbox/.style={draw, rounded corners=2pt, fill=yellow!20, minimum height=10mm, minimum width=22mm, font=\scriptsize\bfseries, align=center},
  tokbox/.style={draw, fill=blue!15, minimum height=6mm, minimum width=11mm, font=\tiny},
  stembox/.style={draw, fill=orange!15, minimum height=6mm, minimum width=11mm, font=\tiny},
  lembox/.style={draw, fill=green!15, minimum height=6mm, minimum width=11mm, font=\tiny}
]
  % ===== 入力文 =====
  \node[inputbox] (in) at (0, 6) {"The cats were running."};

  % 矢印
  \draw[->, very thick] (-3.5, 5.4) -- (-3.5, 4.6);
  \node[stepbox, fill=blue!20] at (-3.5, 4.0) {1. トークン化};

  % ===== ステップ 1: トークン =====
  \node[font=\bfseries] at (3, 4.0) {結果:};
  \node[tokbox] at (4.5, 4.0) {The};
  \node[tokbox] at (5.7, 4.0) {cats};
  \node[tokbox] at (6.9, 4.0) {were};
  \node[tokbox] at (8.1, 4.0) {running};
  \node[tokbox] at (9.3, 4.0) {.};

  % 矢印（ステップ 1 から 2 へ）
  \draw[->, very thick] (-3.5, 3.4) -- (-3.5, 2.6);
  \node[stepbox, fill=orange!20] at (-3.5, 2.0) {2. ステミング};

  % ===== ステップ 2: ステム =====
  \node[font=\bfseries] at (3, 2.0) {結果:};
  \node[stembox] at (4.5, 2.0) {the};
  \node[stembox] at (5.7, 2.0) {cat};
  \node[stembox] at (6.9, 2.0) {were};
  \node[stembox] at (8.1, 2.0) {run};
  \node[stembox] at (9.3, 2.0) {.};
  \node[font=\tiny, gray] at (6.9, 1.4) {\textcolor{red!70!black}{× were は変わらない}};

  % 矢印（ステップ 2 から 3 へ）
  \draw[->, very thick] (-3.5, 1.4) -- (-3.5, 0.6);
  \node[stepbox, fill=green!20] at (-3.5, 0) {3. レンマ化\\\tiny (POS 必要)};

  % ===== ステップ 3: レンマ =====
  \node[font=\bfseries] at (3, 0) {結果:};
  \node[lembox] at (4.5, 0) {the};
  \node[lembox] at (5.7, 0) {cat};
  \node[lembox] at (6.9, 0) {be};
  \node[lembox] at (8.1, 0) {run};
  \node[lembox] at (9.3, 0) {.};
  \node[font=\tiny, gray] at (6.9, -0.6) {\textcolor{green!50!black}{○ were $\to$ be 補正}};

  % POS タグ表示
  \node[font=\tiny, gray] at (4.5, -1.3) {DET};
  \node[font=\tiny, gray] at (5.7, -1.3) {NOUN};
  \node[font=\tiny, gray] at (6.9, -1.3) {VERB};
  \node[font=\tiny, gray] at (8.1, -1.3) {VERB};

  % 比較注釈
  \node[font=\tiny, gray, align=center] at (0, -2.5)
    {ステミング = 接尾辞を機械的に削除（速いがエッジ漏れ）\quad
     レンマ化 = POS と辞書で正規化（正確だが POS が必要）};
\end{tikzpicture}
\end{center}
```

**読み方**：

- **入力**："The cats were running."
- **ステップ 1（トークン化）**：`[The, cats, were, running, .]`——空白と記号で分割
- **ステップ 2（ステミング）**：`cats → cat`、`running → run`。**`were` は変わらない**（Porter ルールが捕えない）
- **ステップ 3（レンマ化）**：POS タグ（DET・NOUN・VERB・VERB）を使い、`were → be` を補正

**核となる教訓**：ステミングは「機械的な接尾辞削除」、レンマ化は「文法知識による正規化」。

---

# Build It — 実装

## 正規表現トークナイザ

```python
import re

def tokenize(text):
    return re.findall(
        r"[A-Za-z]+(?:'[A-Za-z]+)?|[0-9]+|[^\sA-Za-z0-9]",
        text,
    )
```

**3 つのパターン**を優先順で：

1. 内部アポストロフィ付き単語（`don't`・`it's`）
2. 純粋な数字
3. 空白でも英数字でもない任意の単一文字（句読点）

```python
>>> tokenize("The cats weren't running at 3pm.")
['The', 'cats', "weren't", 'running', 'at', '3', 'pm', '.']
```

**失敗パターンに注目**：`3pm` が `[3, pm]` に分かれる——文字列と数字を交互パターンで処理しているから。多くのタスクで十分。URL・メール・ハッシュタグは壊れる。本番では一般パターンの前に専用パターンを追加。

## Porter ステマー（step 1a のみ）

```python
def stem_step_1a(word):
    if word.endswith("sses"): return word[:-2]
    if word.endswith("ies"):  return word[:-2]
    if word.endswith("ss"):   return word
    if word.endswith("s") and len(word) > 1: return word[:-1]
    return word
```

```python
>>> [stem_step_1a(w) for w in ["caresses", "ponies", "caress", "cats"]]
['caress', 'poni', 'caress', 'cat']
```

**ルールを上から読む**：

- `ies → i` ルールが `ponies → poni`（`pony` ではない）を生む。実 Porter は step 1b でこれを修正
- **ルールは競合する。早いルールが勝つ**。**順序が個々のルールより重要**

## ルックアップベースのレンマ化

```python
LEMMA_TABLE = {
    ("running", "VERB"): "run",
    ("ran",     "VERB"): "run",
    ("runs",    "VERB"): "run",
    ("better",  "ADJ"):  "good",
    ("cats",    "NOUN"): "cat",
    ("were",    "VERB"): "be",
    ("was",     "VERB"): "be",
    ("is",      "VERB"): "be",
}

def lemmatize(word, pos):
    key = (word.lower(), pos)
    if key in LEMMA_TABLE: return LEMMA_TABLE[key]
    if pos == "VERB" and word.endswith("ing"): return word[:-3]
    if pos == "NOUN" and word.endswith("s"):   return word[:-1]
    return word.lower()
```

```python
>>> lemmatize("running", "VERB")    # 'run'
>>> lemmatize("cats",    "NOUN")    # 'cat'
>>> lemmatize("better",  "ADJ")     # 'good'
>>> lemmatize("watched", "VERB")    # 'watched' ← フォールバック未対応
```

**最後のケースが教育的瞬間**：`watched` がテーブルになく、フォールバックは `ing` だけ。実レンマ化は `ed`・不規則動詞・比較級・複数（`children → child`）を扱う。だから本番は **WordNet・spaCy の morphologizer・完全な形態素解析器**を使う。

## パイプラインを組む

```python
def preprocess(text, pos_tagger=None):
    tokens = tokenize(text)
    stems = [stem_step_1a(t.lower()) for t in tokens]
    tags = pos_tagger(tokens) if pos_tagger else [(t, "NOUN") for t in tokens]
    lemmas = [lemmatize(word, pos) for word, pos in tags]
    return {"tokens": tokens, "stems": stems, "lemmas": lemmas}
```

POS タガーは Phase 5 Lesson 07 で作る。現時点では全部 `NOUN` にデフォルト、限界を認める。

---

# Use It — NLTK と spaCy

## NLTK

```python
import nltk
nltk.download("punkt_tab")
nltk.download("wordnet")
nltk.download("averaged_perceptron_tagger_eng")

from nltk.tokenize import word_tokenize
from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk import pos_tag

text = "The cats were running."
tokens = word_tokenize(text)
stems = [PorterStemmer().stem(t) for t in tokens]
lemmatizer = WordNetLemmatizer()
tagged = pos_tag(tokens)

def nltk_pos_to_wordnet(tag):
    if tag.startswith("V"): return "v"
    if tag.startswith("J"): return "a"
    if tag.startswith("R"): return "r"
    return "n"

lemmas = [lemmatizer.lemmatize(t, nltk_pos_to_wordnet(tag)) for t, tag in tagged]
```

**`word_tokenize`** は短縮形・Unicode・正規表現が漏らすエッジケースを処理。**`PorterStemmer`** は全 5 フェーズを実行。**`WordNetLemmatizer`** は NLTK の Penn Treebank → WordNet 略号への POS タグ翻訳が必要——**ほとんどのチュートリアルが省く部分**。

## spaCy

```python
import spacy

nlp = spacy.load("en_core_web_sm")
doc = nlp("The cats were running.")

for token in doc:
    print(token.text, token.lemma_, token.pos_)
```

```
The      the     DET
cats     cat     NOUN
were     be      AUX
running  run     VERB
.        .       PUNCT
```

spaCy は **`nlp(text)` の裏に全パイプラインを隠す**——トークン化・POS タグ付け・レンマ化が全部走る。NLTK よりスケール時に速く、デフォルトで正確。トレードオフは**個別コンポーネントを差し替えにくい**こと。

## いつどちらを選ぶか

| 状況 | 選択 |
|---|---|
| 教育・研究・コンポーネント差し替え | **NLTK** |
| 本番・多言語・速度重視 | **spaCy** |
| Transformer パイプライン（どうせモデルの tokenizer を使う） | `tokenizers` / `transformers`、古典前処理スキップ |

---

# 2 つの失敗モード — 誰も警告しない

## 再現性ドリフト

NLTK と spaCy は**バージョン間でトークン化とレンマタイザーの挙動を変える**。spaCy 2.x で `['do', "n't"]` だったものが 3.x で `["don't"]` に。
**訓練時の分布と推論時の分布が違う**——精度が静かに下がり、原因不明。

**対策**：

- `requirements.txt` でライブラリバージョンを固定
- 20 サンプル文の期待トークン化を凍結した**前処理回帰テスト**を書く
- アップグレード時に毎回実行

## 訓練/推論ミスマッチ

aggressive な前処理（小文字化・stopword 削除・ステミング）で訓練、生のユーザ入力でデプロイ → 性能崩壊。**本番 NLP で最多の失敗**。

**対策**：

- 訓練時の前処理を**モデルパッケージ内の関数として配布**
- サービングチームがノートブックのセルを書き直すのに任せない
- 訓練時と推論時で**同一関数**を実行することを保証

---

# AIとのつながり

| 概念 | どこで使われるか |
|---|---|
| トークン化 | あらゆる NLP モデルの第一ステップ |
| Porter ステマー | 古典検索エンジン・スパムフィルタ |
| WordNet レンマ化 | QA システム・セマンティック検索 |
| spaCy パイプライン | 産業 NLP の事実上標準 |
| サブワード（次レッスン以降）| Transformer 系全モデル（BPE・WordPiece・SentencePiece） |
| 前処理ドリフト | MLOps での「データドリフト」一般概念 |

---

# 演習

1. **(易)** `tokenize` を拡張して URL を 1 トークンとして保持。テスト：`tokenize("Visit https://example.com today.")` で URL が 1 トークン。
2. **(中)** **Porter step 1b** を実装：母音を含み `ed` か `ing` で終わる語から削除。**二重子音ルール**（`hopping → hop`、`hopp` ではない）を扱う。
3. **(難)** WordNet をルックアップテーブルに使い、エントリがないとき Porter ステマーにフォールバックするレンマタイザーを構築。タグ付きコーパスで WordNet 単独と Porter 単独に対し精度を測定。

---

# 用語集

| 用語 | よく言われる説明 | 本当の意味 |
|---|---|---|
| トークン | 「単語」 | モデルが消費する単位。単語・サブワード・文字・バイトのいずれか |
| ステム | 「単語の根」 | ルールベース接尾辞削除の結果。実在語とは限らない |
| レンマ | 「辞書形」 | 辞書で引く形。正しく計算するには文法文脈が必要 |
| POS タグ | 「品詞」 | NOUN・VERB・ADJ などのカテゴリ。レンマ化精度に必要 |
| 形態論 | 「語形変化ルール」 | 時制・数・格による語形変化。レンマ化はこれに依存 |

---

# さらに学ぶ

- Porter (1980): [An algorithm for suffix stripping](https://tartarus.org/martin/PorterStemmer/def.txt) — 原論文、5 ページ、今も最良の説明
- [spaCy 101 — linguistic features](https://spacy.io/usage/linguistic-features) — 実パイプラインがどう配線されているか
- [NLTK book, chapter 3](https://www.nltk.org/book/ch03.html) — 思いつかないトークン化エッジケース集
