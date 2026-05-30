---
title: "画像検索とメトリック学習"
subtitle: "検索システムは埋め込み空間の距離で候補をランク付けする。メトリック学習はその空間を「望む意味で距離が機能する」よう形作る規律"
author: "AI Engineering from Scratch — Phase 4 / Lesson 20"
lang: ja
---

# はじめに — 検索 = 埋め込み距離

検索は本番ビジョンで遍在：重複検出・逆画像検索・ビジュアル検索（「類似商品を探す」）・顔再識別・監視用人物 re-ID・eコマースのインスタンスマッチング。**製品問題は常に同じ**：「このクエリ画像を、私のカタログに対してランク付けせよ」。

**2 つの設計決定**がシステム全体を決めます：

1. **埋め込み**：どのモデルがベクトルを生成するか
2. **インデックス**：大規模で最近傍をどう探すか

両者は 2026 年現在ほぼコモディティ（**DINOv2** が埋め込み、**FAISS** がインデックス）。これにより本当に難しい部分が浮上：「**何を類似とみなすか**」をアプリケーションごとに定義し、距離がそれに合うよう埋め込み空間を形作る——**メトリック学習**。

ゴールは次の4つです。

- **Triplet・Contrastive・Proxy ベース**の各メトリック学習損失と、データセット別の選び方
- L2 正規化と cosine 類似度を正しく実装、「同じアイテム」vs「同じクラス」検索の違いを監査
- **FAISS インデックス**を構築、テキスト・画像でクエリ、保留集合で recall@K を報告
- **DINOv2・CLIP・SigLIP** を既製埋め込みバックボーンとして使い、各々がいつ勝つか

---

# 1. 4 つの損失ファミリー

| 損失 | 必要 | 長所 | 短所 |
|---|---|---|---|
| **Contrastive** | (anchor, positive) + 負例 | 単純、任意のペアラベルで動く | 多数の負例なしでは収束遅い |
| **Triplet** | (anchor, positive, negative) | 直感的、マージンの直接制御 | ハードトリプレットマイニングが高価 |
| **NT-Xent / InfoNCE** | ペア + バッチ内マイニング | 大バッチにスケール | 大バッチか momentum queue 必要 |
| **Proxy ベース (ProxyNCA)** | クラスラベルのみ | 高速・安定・マイニング不要 | 小データでプロキシに過学習しがち |

**ほとんどの本番ケース**：事前学習バックボーンから始めて、既製埋め込みがテスト集合で不足するときだけメトリック学習 fine-tune を追加。

---

# 2. Triplet 損失 — 引き寄せと押し離し

```{=latex}
\begin{center}
\begin{tikzpicture}[scale=1.0, font=\scriptsize]
  % ===== 訓練前 =====
  \node[font=\bfseries] at (-3.5, 4.5) {訓練前};
  \draw[gray!40, dashed] (-3.5, 0) circle (3);

  % 訓練前の配置（混在）
  \fill[blue!70]   (-4.5, 2.0) circle (5pt) node[right, font=\tiny] {anchor};
  \fill[green!60!black] (-2.5, 1.5) circle (5pt) node[right, font=\tiny] {positive};
  \fill[red!70]    (-2.8, 2.3) circle (5pt) node[above, font=\tiny] {negative};
  \fill[blue!70]   (-3.0, -1.0) circle (3pt);
  \fill[green!60!black] (-5.0, -0.5) circle (3pt);
  \fill[red!70]    (-4.0, 0.5) circle (3pt);
  \fill[red!70]    (-5.5, 1.5) circle (3pt);
  \fill[green!60!black] (-2.2, 0.0) circle (3pt);

  \node[font=\tiny, gray, align=center] at (-3.5, -3.7)
    {anchor・positive・negative が\\近接、距離が無意味};

  % ===== 矢印（訓練）=====
  \draw[->, thick, gray] (0, 0) -- (1.5, 0) node[midway, above, font=\tiny]{訓練};

  % ===== 訓練後 =====
  \node[font=\bfseries] at (5.5, 4.5) {訓練後};
  \draw[gray!40, dashed] (5.5, 0) circle (3);

  % anchor を中心に
  \fill[blue!70] (5.5, 0) circle (6pt);
  \node[font=\tiny, anchor=east] at (5.4, 0) {a};

  % positive 近く（margin 内）
  \fill[green!60!black] (5.7, 0.9) circle (5pt);
  \node[font=\tiny, anchor=west] at (5.85, 0.9) {p};

  \fill[green!60!black] (4.5, 0.5) circle (3pt);
  \fill[green!60!black] (6.3, -0.4) circle (3pt);
  \fill[green!60!black] (5.0, -0.7) circle (3pt);

  % positive 円（margin）
  \draw[green!50!black, thick, dashed] (5.5, 0) circle (1.2);
  \node[font=\tiny, green!50!black, anchor=west] at (6.7, 1.5) {positive 圏};

  % margin 円（外側）
  \draw[red!70, thick, dashed] (5.5, 0) circle (2.2);

  % negative 遠く（margin 外）
  \fill[red!70] (7.7, 0) circle (5pt);
  \node[font=\tiny, anchor=west] at (7.85, 0) {n};

  \fill[red!70] (3.5, -1.5) circle (3pt);
  \fill[red!70] (4.0, 2.0) circle (3pt);
  \fill[red!70] (7.2, 1.8) circle (3pt);

  % 矢印（引き寄せ・押し離し）
  \draw[->, green!50!black, very thick] (6.2, 0.8) -- (5.8, 0.4);
  \draw[->, red!70, very thick] (6.5, 0) -- (7.5, 0);

  % margin 矢印
  \draw[<->, gray!70] (5.5, 0) -- (6.7, 1) node[midway, right, font=\tiny]{$d_{ap}$};
  \draw[<->, gray!70] (5.5, 0) -- (7.5, -0.3) node[midway, below, font=\tiny]{$d_{an}$};

  \node[font=\tiny, gray, align=center] at (5.5, -3.7)
    {positive を引き寄せ、negative を margin の\\外へ押し離す：$d_{ap} + \text{margin} < d_{an}$};

  % ===== 損失式 =====
  \node[font=\small, align=center, fill=yellow!20, draw=gray!50, rounded corners=2pt, inner sep=4pt]
    at (1, -5)
    {$\mathcal{L} = \max(0,\ \|f(a) - f(p)\|^2 - \|f(a) - f(n)\|^2 + \text{margin})$};

  \node[font=\tiny, gray, align=center] at (1, -6)
    {$d_{ap}$ が短すぎず、$d_{an}$ が長すぎる場合のみ損失 0 \quad
     それ以外は勾配で空間を形作る};
\end{tikzpicture}
\end{center}
```

**読み方**：

- **左（訓練前）**：anchor（青）・positive（緑、同クラス）・negative（赤、別クラス）が**混在**、距離が無意味
- **右（訓練後）**：anchor を中心に、**positive は緑の円内（近い）、negative は赤い margin 外（遠い）**

数式：

$$
\mathcal{L} = \max\!\left(0,\ \|f(a) - f(p)\|^2 - \|f(a) - f(n)\|^2 + \text{margin}\right)
$$

anchor `a` を positive `p` に近づけ、negative `n` から押し離す。`margin` で**ギャップを保証**。

**マイニングが重要**：簡単なトリプレット（`n` が既に `a` から遠い）は損失 0 で**学習に寄与しない**。**ハードトリプレットだけが教える**。**Semi-hard mining**（`n` が `p` より遠いが margin 内）は 2016 年 FaceNet レシピで今も支配的。

---

# 3. Cosine 類似度 vs L2

2 つのメトリック、2 つの規約：

| 指標 | 内容 |
|---|---|
| **Cosine** | ベクトル間角度。L2 正規化済み埋め込みが必要 |
| **L2** | ユークリッド距離。raw でも正規化済みでも動くが、通常は L2 正規化 + 二乗 L2 で使う |

現代ネットでは両者は等価：$\|a - b\|^2 = 2 - 2 \cos(a, b)$ when $\|a\| = \|b\| = 1$。
**埋め込み訓練に合う規約を選ぶ**——混在させると「最近傍」の意味が静かに変わる。

---

# 4. Recall@K

検索の標準メトリック：

$$
\text{Recall@}K = \frac{\text{Top-K 結果に正解マッチを少なくとも 1 個含むクエリの割合}}{\text{総クエリ数}}
$$

**Recall@1, @5, @10 を並べて報告**。Recall@10 が 0.95 で Recall@1 が 0.5 なら、**埋め込み空間の構造は正しいがランキングがノイジー**——より長い fine-tune か re-ranking ステップを試す。

**重複検出には Precision@K** が重要（全 false positive がユーザに見える）、**ビジュアル検索には Recall@K** が製品シグナル。

---

# 5. FAISS — 1 段落

Facebook AI Similarity Search、最近傍探索のデファクトライブラリ。3 つのインデックス選択：

| インデックス | 特徴 |
|---|---|
| **IndexFlatIP / IndexFlatL2** | ブルートフォース、厳密、訓練不要。~ 100 万ベクトルまで |
| **IndexIVFFlat** | K セルに分割、最近セルのみ探索。近似、高速、訓練データ必要 |
| **IndexHNSW** | グラフベース、多クエリで最速、インデックスサイズ大 |

**目安**：10 万ベクトル → IndexFlatIP（cosine）。1000 万 → IndexIVFFlat。1 億+ → 積量子化付き IndexIVFPQ。

---

# 6. インスタンスレベル vs カテゴリレベル検索

同じ名前で**全く違う 2 つの問題**：

| 種類 | 内容 |
|---|---|
| **カテゴリレベル** | 「カタログから猫を見つけて」——クラス条件付き類似度、既製 CLIP/DINOv2 が機能 |
| **インスタンスレベル** | 「**この正確な商品**をカタログから見つけて」——同クラスの視覚的類似物体を細粒度識別、既製は不足、メトリック学習 fine-tune が効く |

**モデルを選ぶ前に、どちらを解いているか必ず問う**。

---

# Build It — 実装

## Triplet 損失

```python
import torch, torch.nn.functional as F

def triplet_loss(anchor, positive, negative, margin=0.2):
    d_ap = F.pairwise_distance(anchor, positive, p=2)
    d_an = F.pairwise_distance(anchor, negative, p=2)
    return F.relu(d_ap - d_an + margin).mean()
```

**1 行**。L2 正規化済みでも raw でも動く。

## Semi-hard マイニング

```python
def semi_hard_negatives(emb, labels, margin=0.2):
    dist = torch.cdist(emb, emb)
    same_class = labels[:, None] == labels[None, :]
    N = emb.size(0)

    # ハード positive（同クラス内で最遠）
    positives = dist.clone()
    positives[~same_class] = float("-inf")
    positives.fill_diagonal_(float("-inf"))
    pos_idx = positives.argmax(dim=1)

    # semi-hard negative（positive より遠いが margin 内）
    semi_hard = dist.clone()
    semi_hard[same_class] = float("inf")
    d_ap = dist[torch.arange(N), pos_idx].unsqueeze(1)
    semi_hard[dist <= d_ap] = float("inf")
    neg_idx = semi_hard.argmin(dim=1)

    # フォールバック：semi-hard がなければ最も近い negative
    fallback = semi_hard[torch.arange(N), neg_idx] == float("inf")
    if fallback.any():
        hardest = dist.clone()
        hardest[same_class] = float("inf")
        neg_idx = torch.where(fallback, hardest.argmin(dim=1), neg_idx)
    return pos_idx, neg_idx
```

各 anchor にクラス内ハード positive + margin 内 semi-hard negative。

## Recall@K

```python
def recall_at_k(query_emb, gallery_emb, query_labels, gallery_labels, k=1):
    sim = query_emb @ gallery_emb.T
    _, top_k = sim.topk(k, dim=-1)
    matches = (gallery_labels[top_k] == query_labels[:, None]).any(dim=-1)
    return matches.float().mean().item()
```

L2 正規化済みなら**内積 top-K = cosine top-K**。

## 統合した訓練ループ

```python
import torch, torch.nn as nn
from torch.optim import Adam

class Encoder(nn.Module):
    def __init__(self, in_dim=128, emb_dim=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 128), nn.ReLU(),
            nn.Linear(128, emb_dim),
        )
    def forward(self, x):
        return F.normalize(self.net(x), dim=-1)                          # ← 出力 L2 正規化

# 6 クラスのプロトタイプを生成、各サンプルはプロトタイプ + ノイズ
torch.manual_seed(0)
num_classes = 6
protos = F.normalize(torch.randn(num_classes, 128), dim=-1)

def sample_batch(bs=32):
    labels = torch.randint(0, num_classes, (bs,))
    x = protos[labels] + 0.15 * torch.randn(bs, 128)
    return x, labels

enc = Encoder()
opt = Adam(enc.parameters(), lr=3e-3)

for step in range(200):
    x, y = sample_batch(32)
    emb = enc(x)
    pos_idx, neg_idx = semi_hard_negatives(emb, y)
    loss = triplet_loss(emb, emb[pos_idx], emb[neg_idx])
    opt.zero_grad(); loss.backward(); opt.step()
```

数百ステップで**クラスごとに 1 つのクラスタ**が形成される。

---

# Use It — 2026 年の本番スタック

| 用途 | 推奨 |
|---|---|
| 汎用ビジュアル検索 | **DINOv2 + FAISS**、既製で動く |
| テキストクエリ | **CLIP + FAISS** |
| インスタンスレベル検索（顔再 ID・ファッション・eコマース） | **fine-tuned DINOv2 + FAISS** |
| マネージド | **Milvus / Weaviate / Qdrant**（FAISS or HNSW のラッパー） |

**SOTA インスタンス検索のレシピ**：DINOv2 バックボーン → 埋め込みヘッド追加 → インスタンスラベル付きペアで triplet または InfoNCE で fine-tune → FAISS にインデックス。

---

# AIとのつながり

| 概念 | どこで使われるか |
|---|---|
| Triplet 損失 | FaceNet、顔認識、人物 re-ID |
| InfoNCE | CLIP・SimCLR、現代の埋め込み学習標準 |
| Semi-hard マイニング | 製品レベル検索、ハードネガティブが重要なタスク |
| ProxyNCA | 商業 e コマース検索 |
| DINOv2 + FAISS | 汎用ビジュアル検索の事実上標準 |
| HNSW | ベクトル DB（Milvus・Weaviate）の内部実装 |
| Recall@K | 検索評価の業界標準 |

---

# 演習

1. **(易)** 上のトイ例を実行、訓練前後の埋め込みを PCA で 2D プロット、**6 つのクラスタの形成**を可視化。
2. **(中)** **ProxyNCA 損失**を実装：クラスあたり 1 つの学習可能「プロキシ」、cosine 類似度上の標準 cross-entropy。トイデータでの収束速度を triplet と比較。
3. **(難)** ImageNet 検証集合 1,000 画像を DINOv2 で HuggingFace 経由で埋め込み、FAISS flat インデックスを構築、同画像をクエリにして **Recall@{1, 5, 10}** を報告（1.0 になるはず）。さらに ImageNet ラベルを真値とした保留分割で評価。

---

# 用語集

| 用語 | よく言われる説明 | 本当の意味 |
|---|---|---|
| メトリック学習 | 「空間を形作る」 | 出力空間の距離が目標類似度を反映するよう Encoder を訓練 |
| Triplet 損失 | 「引き寄せ・押し離し」 | $L = \max(0, d(a,p) - d(a,n) + \text{margin})$、メトリック学習の正典 |
| Semi-hard マイニング | 「有用な negatives」 | positive より遠いが margin 内の negatives、経験的に最も情報量大 |
| Proxy ベース損失 | 「クラスプロトタイプ」 | クラスあたり学習プロキシ 1 つ、プロキシ類似度の cross-entropy、ペアマイニング不要 |
| Recall@K | 「Top-K ヒット率」 | Top-K に少なくとも 1 個の正解結果があるクエリ割合 |
| インスタンス検索 | 「この正確なもの」 | 細粒度マッチング、既製特徴では通常不足 |
| FAISS | 「NN ライブラリ」 | Facebook の最近傍ライブラリ、厳密・近似インデックスをサポート |
| HNSW | 「グラフインデックス」 | Hierarchical Navigable Small World、小メモリオーバーヘッドで高速近似 NN |

---

# さらに学ぶ

- Schroff et al. (2015): [FaceNet](https://arxiv.org/abs/1503.03832) — triplet 損失 / semi-hard マイニング論文
- Hermans et al. (2017): [In Defense of the Triplet Loss for Person Re-ID](https://arxiv.org/abs/1703.07737) — triplet fine-tuning 実践ガイド
- [FAISS 公式ドキュメント](https://github.com/facebookresearch/faiss/wiki) — 各インデックス・各トレードオフ
- Kim et al. (2021): [SMoT: Metric Learning Taxonomy](https://arxiv.org/abs/2010.06927) — 現代損失とその関係性のサーベイ
