---
title: "RAG のための Chunking 戦略"
subtitle: "Phase 5 · Lesson 23 — Chunking は埋め込み選定と同じくらい効く"
author: "AI Engineering from Scratch"
lang: ja
---

# RAG のための Chunking 戦略

> **Chunking の設定は、埋め込みモデル選定と同じくらい検索品質に影響する**（Vectara NAACL 2025）。
> Chunking を誤ると、どんな reranker でも救えない。

**タイプ:** Build（自前で組む）
**言語:** Python
**前提:** Phase 5 · 14（情報検索）, Phase 5 · 22（埋め込みモデル）
**所要:** 約 60 分

---

## 1. 何を解く問題か

50 ページの契約書を RAG に入れる。ユーザーが訊く: **「解約条項は？」**
取得結果は **表紙**。なぜか。

- 埋め込みは 512 トークンチャンクで学習されている。
- 解約条項は 20 ページ目にあり、**ページ区切りでぶった切られている**。
- 周囲にクエリと紐づくキーワードが無い。

直し方は **「良い埋め込みモデルを買う」ではない**。**Chunking を直す**。
どの大きさで、どこで切るか、オーバーラップは要るか、周辺コンテキストは付けるか。

2026 年 2 月のベンチマーク結果は意外なものでした:

- **Vectara 2026**: **recursive 512 トークン** が semantic chunking に勝つ（69% vs 54%）。
- **SPLADE + Mistral-8B / Natural Questions**: オーバーラップに **測定可能な利得ゼロ**。
- **Context cliff**: 約 2,500 トークン付近で **応答品質が急落**。

「当然これだろう」（semantic, 20% overlap, 1000 トークン）は **間違っていることが多い**。
このレッスンでは 6 つの戦略の直観を作り、**どこで何を選ぶか** に名前を付けます。

---

## 2. 中心となる概念

### 2.1 6 つの戦略

| 戦略 | 仕組み | 強み | 弱み |
|------|--------|------|------|
| **Fixed** | N 文字 / トークンごと固定分割 | 圧縮率最良、最単純 | 文の途中で切る、意味整合性に弱い |
| **Recursive** | `\n\n` → `\n` → `.` → ` ` の順で試す（LangChain `RecursiveCharacterTextSplitter`） | **2026 年の既定** | 言語固有の境界には弱い |
| **Semantic** | 文を埋め込み、隣接コサイン類似度が閾値以下で分割 | 話題の一貫性を保つ | 40 トークンの破片を作りがち、計算重い |
| **Sentence** | 文境界で分割、または N 文窓 | ~5k トークン以下は semantic と同等で安い | 構造ヒントなし |
| **Parent-Document** | **小さな子チャンクで検索 → 大きな親チャンクをコンテキストとして返す** | 検索が劣化しても親が拾う | 実装やや複雑 |
| **Late Chunking (2024)** | 文書全体をトークンレベルで埋め込み → pool してチャンクベクトル化 | チャンク間文脈を保存 | 長文脈エンコーダ必須、計算高 |
| **Contextual Retrieval (Anthropic 2024)** | 各チャンクに LLM 生成の位置サマリーをプリペンド | **Anthropic 自社ベンチで +35〜50%** | 索引コスト高 |

### 2.2 既定を超える経験則：**クエリ種別に合わせる**

| クエリ種別 | チャンクサイズ |
|-----------|---------------|
| Factoid（「CEO の名前は？」） | 256〜512 トークン |
| Analytical / multi-hop | 512〜1024 トークン |
| 章まるごと理解 | 1024〜2048 トークン |

NVIDIA 2026 ベンチマーク。**答えを含める分 + 局所文脈** が入る大きさで、**かつ top-K がノイズに埋もれない** 程度に小さく。

### 2.3 図解：6 戦略の同一段落への適用

下図は同じ 5 文の段落に 4 戦略を当てた結果を並べた比較。

```{=latex}
\begin{center}
\begin{tikzpicture}[
  sent/.style={draw, rounded corners=2pt, minimum width=1.1cm, minimum height=0.55cm,
               font=\tiny\ttfamily, fill=gray!12},
  fixchk/.style={draw, rounded corners=2pt, fill=blue!18, font=\tiny, align=center,
                 minimum height=0.55cm},
  recchk/.style={draw, rounded corners=2pt, fill=green!22, font=\tiny, align=center,
                 minimum height=0.55cm},
  semchk/.style={draw, rounded corners=2pt, fill=orange!22, font=\tiny, align=center,
                 minimum height=0.55cm},
  parchk/.style={draw, rounded corners=2pt, fill=red!18, font=\tiny, align=center,
                 minimum height=0.55cm},
  lbl/.style={font=\tiny, anchor=east}
]
  \node[lbl] at (-0.4, 4.0) {原文（5 文）:};
  \node[sent] at (0.4, 4.0) {s1};
  \node[sent] at (1.6, 4.0) {s2};
  \node[sent] at (2.8, 4.0) {s3};
  \node[sent] at (4.0, 4.0) {s4};
  \node[sent] at (5.2, 4.0) {s5};

  \node[lbl] at (-0.4, 3.0) {Fixed:};
  \node[fixchk, minimum width=2.4cm] at (1.0, 3.0) {s1+s2前半};
  \node[fixchk, minimum width=2.4cm] at (3.4, 3.0) {s2後半+s3};
  \node[fixchk, minimum width=1.5cm] at (5.45, 3.0) {s4+s5};
  \node[font=\tiny, anchor=west, gray] at (6.4, 3.0) {文の途中で切る};

  \node[lbl] at (-0.4, 2.0) {Recursive:};
  \node[recchk, minimum width=2.4cm] at (1.0, 2.0) {s1, s2};
  \node[recchk, minimum width=2.4cm] at (3.4, 2.0) {s3, s4};
  \node[recchk, minimum width=1.2cm] at (5.3, 2.0) {s5};
  \node[font=\tiny, anchor=west, green!50!black] at (6.4, 2.0) {区切り階層を尊重};

  \node[lbl] at (-0.4, 1.0) {Semantic:};
  \node[semchk, minimum width=3.6cm] at (1.6, 1.0) {s1, s2, s3 (同話題)};
  \node[semchk, minimum width=2.4cm] at (4.6, 1.0) {s4, s5 (別話題)};
  \node[font=\tiny, anchor=west, orange!70!black] at (6.4, 1.0) {類似度ジャンプで分割};

  \node[lbl] at (-0.4, 0.0) {Parent-Doc:};
  \node[parchk, minimum width=6.0cm] at (2.8, 0.0) {親: s1〜s5};
  \node[font=\tiny, anchor=west, red!70!black] at (6.4, 0.0) {子で検索 → 親返却};
  \node[recchk, minimum width=0.9cm] at (0.4, -0.7) {子1};
  \node[recchk, minimum width=0.9cm] at (1.5, -0.7) {子2};
  \node[recchk, minimum width=0.9cm] at (2.6, -0.7) {子3};
  \node[recchk, minimum width=0.9cm] at (3.7, -0.7) {子4};
  \node[recchk, minimum width=0.9cm] at (4.8, -0.7) {子5};
\end{tikzpicture}
\end{center}
```

- **Fixed（青）**: バイト数で機械的に切るので、文が途中で割れる。
- **Recursive（緑）**: 区切り階層（段落 → 文 → 単語）を尊重しながらまとめる。
- **Semantic（橙）**: 話題が切り替わる位置で分割。
- **Parent-Document（赤）**: **検索は子チャンク、返却は親ブロック**。子の検索が外れても親で文脈を拾える。

---

## 3. Build It — 自前で組む

### 3.1 Fixed と Recursive

```python
def chunk_fixed(text, size=512, overlap=0):
    step = size - overlap
    return [text[i:i + size] for i in range(0, len(text), step)]


def chunk_recursive(text, size=512, seps=("\n\n", "\n", ". ", " ")):
    if len(text) <= size:
        return [text]
    for sep in seps:
        if sep not in text:
            continue
        parts = text.split(sep)
        chunks = []
        buf = ""
        for p in parts:
            if len(p) > size:
                if buf:
                    chunks.append(buf)
                    buf = ""
                chunks.extend(chunk_recursive(p, size=size, seps=seps[1:] or (" ",)))
                continue
            candidate = buf + sep + p if buf else p
            if len(candidate) <= size:
                buf = candidate
            else:
                if buf:
                    chunks.append(buf)
                buf = p
        if buf:
            chunks.append(buf)
        return [c for c in chunks if c.strip()]
    return chunk_fixed(text, size)
```

### 3.2 Semantic chunking

```python
def chunk_semantic(text, encoder, threshold=0.6, min_chars=200, max_chars=2048):
    sentences = split_sentences(text)
    if not sentences:
        return []
    embs = encoder.encode(sentences, normalize_embeddings=True)
    chunks = [[sentences[0]]]
    for i in range(1, len(sentences)):
        sim = float(embs[i] @ embs[i - 1])
        current_len = sum(len(s) for s in chunks[-1])
        if sim < threshold and current_len >= min_chars:
            chunks.append([sentences[i]])
        else:
            chunks[-1].append(sentences[i])

    result = []
    for group in chunks:
        text_group = " ".join(group)
        if len(text_group) > max_chars:
            result.extend(chunk_recursive(text_group, size=max_chars))
        else:
            result.append(text_group)
    return result
```

`threshold` はドメインでチューニング。**高すぎ → 破片化、低すぎ → 1 つの巨大チャンク**。

### 3.3 Parent-Document

```python
def chunk_parent_child(text, parent_size=2048, child_size=256):
    parents = chunk_recursive(text, size=parent_size)
    mapping = []
    for p_idx, parent in enumerate(parents):
        children = chunk_recursive(parent, size=child_size)
        for child in children:
            mapping.append({"child": child, "parent_idx": p_idx, "parent": parent})
    return mapping


def retrieve_parent(child_query, mapping, encoder, top_k=3):
    child_embs = encoder.encode([m["child"] for m in mapping],
                                normalize_embeddings=True)
    q_emb = encoder.encode([child_query], normalize_embeddings=True)[0]
    scores = child_embs @ q_emb
    top = np.argsort(-scores)[:top_k]
    seen, parents = set(), []
    for i in top:
        if mapping[i]["parent_idx"] not in seen:
            parents.append(mapping[i]["parent"])
            seen.add(mapping[i]["parent_idx"])
    return parents
```

**ポイント**: 親の重複を必ず除く。複数の子が同じ親に紐づくので、そのまま返すと **コンテキスト窓を浪費** する。

### 3.4 Contextual Retrieval（Anthropic パターン）

```python
def contextualize_chunks(document, chunks, llm):
    context_prompts = [
        f"""<document>{document}</document>
Here is the chunk to situate: <chunk>{c}</chunk>
Write 50-100 words placing this chunk in the document's context."""
        for c in chunks
    ]
    contexts = llm.batch(context_prompts)
    return [f"{ctx}\n\n{c}" for ctx, c in zip(contexts, chunks)]
```

**コンテキスト化されたチャンクを索引**。検索時、周辺信号が増えて精度が上がる。
**索引コストは LLM 1 呼び出し / チャンク** なので、大規模コーパスでは Prompt Caching を使う前提。

### 3.5 評価

```python
def recall_at_k(queries, corpus_chunks, encoder, k=5):
    chunk_embs = encoder.encode(corpus_chunks, normalize_embeddings=True)
    hits = 0
    for q_text, gold_idxs in queries:
        q_emb = encoder.encode([q_text], normalize_embeddings=True)[0]
        top = np.argsort(-(chunk_embs @ q_emb))[:k]
        if any(i in gold_idxs for i in top):
            hits += 1
    return hits / len(queries)
```

**必ずベンチマーク**。自コーパスでの「最良」は、どのブログ記事とも一致しないかもしれない。

---

## 4. ハマりどころ

### 4.1 Factoid だけで評価する

Factoid と multi-hop で勝者は **大きく変わる**。クエリ種別で **層化した eval セット** を作ること。

### 4.2 最小サイズなしの Semantic

40 トークンの破片を量産して検索を悪化させる。**`min_tokens` を必ず強制**。

### 4.3 カーゴカルト的オーバーラップ

2026 年の研究では、**オーバーラップは利得ゼロで索引コストだけ倍** になることが多い。**測定せずに既定で 20%** を入れるのは典型的なアンチパターン。

### 4.4 min/max を強制しない

5 トークンも 5000 トークンも、どちらも検索を壊す。**clamp** が必須。

### 4.5 Cross-doc chunking

**チャンクが 2 つの文書をまたぐ** ことを絶対に許可しない。常に **文書単位で chunk → マージ**。

---

## 5. Use It — 2026 年の本番スタック

| 状況 | 戦略 |
|------|------|
| 初回構築、未知コーパス | Recursive 512 トークン、overlap 0 |
| Factoid QA | Recursive 256〜512 トークン |
| Analytical / multi-hop | Recursive 512〜1024 トークン + Parent-Document |
| 相互参照が重い（契約・論文） | Late chunking or Contextual Retrieval |
| 会話 / 対話コーパス | ターン単位 + 話者メタデータ |
| 短発話（ツイート・レビュー） | **1 文書 = 1 チャンク** |

**Recursive 512 で開始**。50 クエリの eval で Recall@5 を測り、そこからチューニング。

---

## 6. Ship It — 残しておくスキル

`outputs/skill-chunker.md`:

```markdown
---
name: chunker
description: コーパスとクエリ分布に応じて chunking 戦略・サイズ・overlap を選定。
version: 1.0.0
phase: 5
lesson: 23
tags: [nlp, rag, chunking]
---

コーパス（文書タイプ・平均長・ドメイン）とクエリ分布（factoid / analytical / multi-hop）
を受け取り、以下を出力する:

1. 戦略。Recursive / sentence / semantic / parent-document / late / contextual。理由。
2. チャンクサイズ。トークン数。クエリ種別との適合理由。
3. Overlap。既定 0。0 超は ablation 結果で正当化。
4. Min/max 強制。`min_tokens`, `max_tokens` ガード。
5. 評価計画。Recall@5 を 50 クエリの層化 eval セット（factoid / analytical / multi-hop）で計測。

Min/max 強制無しの chunking 戦略は拒否する。
ablation で利得を示せない 20% 超 overlap は拒否する。
最小トークン下限なしの semantic chunking はフラグを立てる。
```

---

## 7. 練習問題

1. **Easy:** 20 ページの文書を fixed(512,0) / recursive(512,0) / recursive(512,100) でチャンク。チャンク数と境界品質を比較。
2. **Medium:** 5 文書 × 30 クエリの eval セットで recursive / semantic / parent-document の Recall@5 を比較。ブログの「ベスト」と一致するか。
3. **Hard:** Contextual Retrieval を実装。ベースライン recursive 比で MRR の改善と、索引コスト（LLM 呼び出し数）を報告。

---

## 8. 用語集

| 用語 | よく語られる説明 | 実際の意味 |
|------|-----------------|-----------|
| Chunk | 文書の一片 | 埋め込み・索引・取得の対象になるサブ単位。 |
| Overlap | 安全マージン | 隣接チャンク間で共有する N トークン。2026 ベンチでは無益なことが多い。 |
| Semantic chunking | 賢い chunking | 隣接文の埋め込み類似度が下がる場所で分割。 |
| Parent-document | 2 階層検索 | 子で検索 → 親で返す。 |
| Late chunking | 埋め込み後に chunk | トークンレベルで全文書を埋め込み、pool でチャンクベクトル化。 |
| Contextual retrieval | Anthropic 流 | LLM 生成サマリーを各チャンクにプリペンドして索引。 |
| Context cliff | 2500 トークンの壁 | RAG で 2.5k トークン付近から品質が急落する現象（Jan 2026）。 |

---

## 9. さらに学ぶ

- **LangChain Recursive Character Splitter docs** — 本番既定。
- **Vectara (2024, NAACL 2025).** *Chunking configurations analysis* — chunking は埋め込み選定と同等の影響。
- **Jina AI (2024).** *Late Chunking in Long-Context Embedding Models* — late chunking 原論文。
- **Anthropic.** *Contextual Retrieval* — LLM サマリープリペンドで Retrieval +35〜50%。
- **NVIDIA 2026 chunk-size benchmark** — クエリ種別ごとのチャンクサイズ最適値。
