---
title: "オープン語彙 Vision — CLIP"
subtitle: "画像エンコーダとテキストエンコーダを一緒に訓練し、対応する (画像, キャプション) ペアが共有空間の同じ点に着地するようにする。トリックはそれだけ"
author: "AI Engineering from Scratch — Phase 4 / Lesson 18"
lang: ja
---

# はじめに — 「閉じた語彙」から「自然言語クラス」へ

伝統的分類器は**閉じた語彙**：1,000 クラス ImageNet モデルは 1,000 ラベルしか予測できない。**新カテゴリには毎回ラベル付きデータと再訓練ヘッド**が必要。

**CLIP（Radford ら、OpenAI 2021）**が示しました：Web からスクレイプした **4 億組の (画像, キャプション) ペア**で訓練すると、**推論時に任意のカテゴリ集合**——純粋な自然言語で記述——に分類できるモデルが生まれる。**文を書けば新クラスを与えられる**。

この能力——**ゼロショット転移**——が、**現代の全ビジョンシステムが CLIP 系チェックポイントから始まる**理由：

- **検出**（Grounding DINO・OWL-ViT）
- **セグメンテーション**（CLIPSeg・SAM）
- **検索**・コンテンツモデレーション
- **VLM**（LLaVA・Qwen-VL・InternVL）
- **テキスト→画像生成**（Stable Diffusion・DALL-E 3）

すべて **CLIP 風統合埋め込み**の上に構築されています。

ゴールは次の4つです。

- CLIP の**2 タワーアーキテクチャ**と contrastive 訓練目的関数
- 事前学習 CLIP（または SigLIP）でタスク固有訓練なしのゼロショット分類
- ゼロショット分類をゼロから実装：クラスプロンプトをエンコード・cosine 類似度・argmax
- CLIP・SigLIP・OpenCLIP・LLaVA / LLaMA-vision——2026 年の各用途

---

# 1. 2 タワー + N×N コントラスティブ行列

CLIP の核心を 1 枚で：

```{=latex}
\begin{center}
\begin{tikzpicture}[scale=0.7, font=\scriptsize,
  encbox/.style={draw, rounded corners=2pt, minimum height=10mm, minimum width=22mm, align=center, font=\scriptsize\bfseries},
  emb/.style={draw, fill=blue!10, minimum height=6mm, minimum width=14mm, font=\tiny}
]
  % ===== 上：2 タワー =====
  \node[font=\bfseries, blue!70!black] at (-5, 7.5) {画像タワー};
  \node[font=\bfseries, orange!80!black] at (5, 7.5) {テキストタワー};

  % 画像（左）
  \foreach \i/\img in {0/犬, 1/猫, 2/車, 3/家} {
    \pgfmathsetmacro{\yy}{6.5 - \i * 0.7}
    \draw[fill=blue!10] (-7, \yy) rectangle (-6.4, \yy + 0.55);
    \node[font=\tiny] at (-6.7, \yy + 0.27) {\img};
  }

  \node[encbox, fill=blue!20] (ienc) at (-4.5, 5.0)
    {Image Encoder\\\tiny ViT-L/14};

  \draw[->] (-6, 5.0) -- (ienc);

  % 画像埋め込み
  \node[emb] (i1) at (-2, 6.5) {$I_1$};
  \node[emb] (i2) at (-2, 5.8) {$I_2$};
  \node[emb] (i3) at (-2, 5.1) {$I_3$};
  \node[emb] (i4) at (-2, 4.4) {$I_4$};
  \draw[->] (ienc) -- (-2.5, 5.5);

  % テキスト（右）
  \foreach \i/\txt in {0/{a dog}, 1/{a cat}, 2/{a car}, 3/{a house}} {
    \pgfmathsetmacro{\yy}{6.5 - \i * 0.7}
    \draw[fill=orange!10] (6, \yy) rectangle (7.5, \yy + 0.55);
    \node[font=\tiny] at (6.75, \yy + 0.27) {\txt};
  }

  \node[encbox, fill=orange!20] (tenc) at (4.5, 5.0)
    {Text Encoder\\\tiny Transformer};

  \draw[->] (6, 5.0) -- (tenc);

  % テキスト埋め込み
  \node[emb, fill=orange!10] (t1) at (2, 6.5) {$T_1$};
  \node[emb, fill=orange!10] (t2) at (2, 5.8) {$T_2$};
  \node[emb, fill=orange!10] (t3) at (2, 5.1) {$T_3$};
  \node[emb, fill=orange!10] (t4) at (2, 4.4) {$T_4$};
  \draw[->] (tenc) -- (2.5, 5.5);

  % ===== 下：N×N 類似度行列 =====
  \node[font=\bfseries] at (0, 3) {N×N コサイン類似度行列};

  % 4×4 グリッド
  \foreach \i in {0,1,2,3} {
    \foreach \j in {0,1,2,3} {
      \pgfmathsetmacro{\xx}{-2 + \j * 1}
      \pgfmathsetmacro{\yy}{1.8 - \i * 0.7}
      \pgfmathtruncatemacro{\diag}{ifthenelse(\i == \j, 1, 0)}
      \ifnum\diag=1
        \fill[green!40] (\xx, \yy) rectangle (\xx + 0.9, \yy + 0.65);
        \node[font=\tiny, white, font=\tiny\bfseries] at (\xx + 0.45, \yy + 0.32) {高};
      \else
        \fill[red!15] (\xx, \yy) rectangle (\xx + 0.9, \yy + 0.65);
        \node[font=\tiny, gray] at (\xx + 0.45, \yy + 0.32) {低};
      \fi
      \draw[gray!50] (\xx, \yy) rectangle (\xx + 0.9, \yy + 0.65);
    }
  }

  % 行ラベル
  \foreach \i/\lab in {0/$I_1$, 1/$I_2$, 2/$I_3$, 3/$I_4$} {
    \pgfmathsetmacro{\yy}{2.05 - \i * 0.7}
    \node[font=\tiny, anchor=east] at (-2.1, \yy) {\lab};
  }
  % 列ラベル
  \foreach \j/\lab in {0/$T_1$, 1/$T_2$, 2/$T_3$, 3/$T_4$} {
    \pgfmathsetmacro{\xx}{-1.55 + \j * 1}
    \node[font=\tiny, anchor=south] at (\xx, 2.5) {\lab};
  }

  % 凡例
  \fill[green!40] (3.5, 2.0) rectangle (4.0, 2.4);
  \node[font=\tiny, anchor=west] at (4.1, 2.2) {対角 = 正例ペア（押し上げ）};
  \fill[red!15] (3.5, 1.3) rectangle (4.0, 1.7);
  \node[font=\tiny, anchor=west] at (4.1, 1.5) {オフ対角 = 負例（押し下げ）};

  % 損失式
  \node[font=\tiny, align=center, fill=yellow!20, draw=gray!50, rounded corners=2pt, inner sep=3pt]
    at (0, -0.5)
    {$\mathcal{L} = \tfrac{1}{2}\left[\text{CE}(\text{sim}, \text{diag}) + \text{CE}(\text{sim}^T, \text{diag})\right]$\\
     \tiny 対称 cross-entropy：image$\to$text と text$\to$image 両方向の検索};

  % キャプション
  \node[font=\tiny, gray, align=center] at (0, -2.0)
    {2 つの独立な Encoder が同次元 (例 1024) に射影 \quad
     L2 正規化後、内積 = cosine 類似度\\
     N×N 行列を作り、\textbf{対角を最大化、オフ対角を最小化}するよう両 Encoder を訓練};
\end{tikzpicture}
\end{center}
```

**読み方**：

- **画像タワー（左、青）**：ViT-L/14 が画像を 1024 次元埋め込み $I_1, \ldots, I_N$ に
- **テキストタワー（右、橙）**：Transformer がキャプションを同次元埋め込み $T_1, \ldots, T_N$ に
- 両者を L2 正規化し内積 = cosine 類似度
- **N×N 行列**を構築、**対角（正例ペア）が緑＝高**、**オフ対角（負例）が赤＝低**になるよう両 Encoder を訓練

---

# 2. 目的関数 — 対称 Cross-Entropy

バッチ $N$ 個の $(\text{image}, \text{caption})$ ペア。$N \times N$ 類似度行列を構築。両 Encoder を訓練して**対角（マッチペア）の類似度を高く、オフ対角（非マッチ）を低く**：

$$
\text{sim} = \frac{I \cdot T^\top}{\tau}, \qquad
\mathcal{L}_{i \to t} = \text{CE}(\text{sim}, \text{arange}(N))
$$
$$
\mathcal{L}_{t \to i} = \text{CE}(\text{sim}^\top, \text{arange}(N)), \qquad
\mathcal{L} = \tfrac{1}{2}(\mathcal{L}_{i \to t} + \mathcal{L}_{t \to i})
$$

**対称**な理由：image→text 検索と text→image 検索の両方で動作する必要。`τ`（温度）は通常学習可能スカラー、$0.07$ で初期化。

---

# 3. SigLIP — より良い損失

**SigLIP (Zhai ら 2023)** は softmax を**ペア別 sigmoid** に置換：

$$
\mathcal{L} = \frac{1}{N^2} \sum_{i, j} \log\left(1 + \exp(-y_{ij} \cdot \text{sim}_{ij})\right), \qquad y_{ij} = \begin{cases} +1 & i = j \\ -1 & i \neq j \end{cases}
$$

ペア別損失は CLIP に必要な**バッチレベル正規化を取り除く**。**SigLIP は小バッチでよりよく訓練でき、等データで CLIP と同等以上**。

---

# 4. ゼロショット分類 — 5 ステップ

訓練済み CLIP で：

1. 各クラスに**プロンプトを作る**：`"a photo of a {class}"`
2. 全クラスプロンプトをテキストエンコーダで → `T` 形状 `(C, d)`
3. テスト画像をエンコード → `I` 形状 `(1, d)`
4. 類似度 = `I @ T.T` 形状 `(1, C)`
5. **argmax** → 予測クラス

## プロンプトエンジニアリングが効く

OpenAI は ImageNet 用に**80 個のプロンプトテンプレート**を公開：
`"a photo of a {}"`、`"a blurry photo of a {}"`、`"a sketch of a {}"`...
**クラスごとに全テンプレート埋め込みの平均**を取ると追加 1〜3% Top-1 精度。

---

# 5. 2026 年の CLIP 系利用先

| 用途 | 例 |
|---|---|
| ゼロショット分類 | 直接利用 |
| 画像検索 | 全画像を 1 度埋め込み、推論時にクエリを埋め込み |
| テキスト条件付き検出 | Grounding DINO・OWL-ViT が検出器に CLIP テキストタワーをラップ |
| テキスト条件付きセグメンテーション | CLIPSeg・SAM がテキストプロンプト入力に CLIP を使用 |
| VLM | LLaVA・Qwen-VL・InternVL が CLIP 系ビジョン Encoder を LLM に配線 |
| テキスト→画像生成 | Stable Diffusion・DALL-E 3 が CLIP テキスト埋め込みで条件付け |

**共有埋め込み空間があれば、全 Vision+言語タスクが距離計算になる**。

---

# Build It — 実装

## 最小 2 タワーモデル

実 CLIP は ViT + Transformer。本レッスンでは事前抽出特徴上の小 MLP で CPU でも訓練信号が見えるように：

```python
import torch, torch.nn as nn, torch.nn.functional as F

class TwoTower(nn.Module):
    def __init__(self, img_in=128, txt_in=64, emb=64):
        super().__init__()
        self.image_proj = nn.Sequential(
            nn.Linear(img_in, 128), nn.ReLU(), nn.Linear(128, emb)
        )
        self.text_proj = nn.Sequential(
            nn.Linear(txt_in, 128), nn.ReLU(), nn.Linear(128, emb)
        )
        self.logit_scale = nn.Parameter(torch.ones([]) * 2.6592)         # ln(1/0.07)

    def forward(self, img_feats, txt_feats):
        i = F.normalize(self.image_proj(img_feats), dim=-1)
        t = F.normalize(self.text_proj(txt_feats), dim=-1)
        return i, t, self.logit_scale.exp()
```

2 つの射影・共有次元出力・学習可能温度。**実 CLIP API と同じ形**。

## Contrastive 損失

```python
def clip_loss(image_emb, text_emb, logit_scale):
    N = image_emb.size(0)
    sim = logit_scale * image_emb @ text_emb.T
    targets = torch.arange(N, device=sim.device)
    l_i = F.cross_entropy(sim, targets)
    l_t = F.cross_entropy(sim.T, targets)
    return (l_i + l_t) / 2
```

対称。`logit_scale` が高い = softmax がシャープ = 自信あり、但し不安定リスク。

## ゼロショット分類器

```python
@torch.no_grad()
def zero_shot_classify(model, image_feats, class_text_feats, class_names):
    """
    image_feats:      (N, img_in)
    class_text_feats: (C, txt_in)   クラスあたり平均埋め込み 1 個
    """
    i = F.normalize(model.image_proj(image_feats), dim=-1)
    t = F.normalize(model.text_proj(class_text_feats), dim=-1)
    sim = i @ t.T
    pred = sim.argmax(dim=-1)
    return [class_names[p] for p in pred.tolist()]
```

**1 ステップ 1 行**。これが本番 CLIP チェックポイントでのゼロショット手順そのもの。

## 動作確認

```python
torch.manual_seed(0)
model = TwoTower()
img = torch.randn(8, 128)
txt = torch.randn(8, 64)
i, t, scale = model(img, txt)
loss = clip_loss(i, t, scale)
print(f"バッチサイズ: {i.size(0)}   損失: {loss.item():.3f}")
```

未訓練モデルでは損失 ≈ $\log(N) = \log(8) = 2.08$——構造未学習時の対称 CE のターゲット。

---

# Use It — OpenCLIP

**2026 年のコミュニティデフォルト**：

```python
import open_clip, torch
from PIL import Image

model, _, preprocess = open_clip.create_model_and_transforms(
    "ViT-B-32", pretrained="laion2b_s34b_b79k"
)
tokenizer = open_clip.get_tokenizer("ViT-B-32")

image = preprocess(Image.open("dog.jpg")).unsqueeze(0)
text = tokenizer(["a photo of a dog", "a photo of a cat", "a photo of a car"])

with torch.no_grad():
    image_features = model.encode_image(image)
    text_features  = model.encode_text(text)
    image_features = image_features / image_features.norm(dim=-1, keepdim=True)
    text_features  = text_features  / text_features.norm(dim=-1, keepdim=True)
    probs = (100.0 * image_features @ text_features.T).softmax(dim=-1)
print(probs)
```

**SigLIP** は新しく小規模で良訓練、新規プロジェクトで推奨：`google/siglip-base-patch16-224`。Hugging Face が両方配布。

---

# AIとのつながり

| 概念 | どこで使われるか |
|---|---|
| 2 タワー contrastive | CLIP・SigLIP・ALIGN・FLIP——全 image-text 基盤 |
| ゼロショット転移 | あらゆる現代 vision 製品の出発点 |
| プロンプトテンプレート | LLM プロンプトエンジニアリングへの直接の先祖 |
| 温度学習可能化 | 全 contrastive モデルの標準 |
| Grounding DINO・OWL-ViT | テキスト条件付き検出 |
| LLaVA / Qwen-VL | VLM の Vision Encoder |
| Stable Diffusion テキスト埋め込み | CLIP/T5 で条件付け |

---

# 演習

1. **(易)** 事前学習 OpenCLIP ViT-B/32 で **80-template プロンプト集**で CIFAR-10 ゼロショット分類。Top-1 精度を報告（**85〜90%** 程度のはず）。
2. **(中)** 単一テンプレート `"a photo of a {}"` vs 80 テンプレート平均で同 CIFAR-10 タスクを比較。**ギャップを定量化し、テンプレートが効く理由を説明**。
3. **(難)** **ゼロショット画像検索インデックス**を構築：1,000 画像を CLIP で埋め込み、FAISS インデックスを作り、自然言語記述でクエリ。手書き 20 クエリで**Recall@5** を報告。

---

# 用語集

| 用語 | よく言われる説明 | 本当の意味 |
|---|---|---|
| 2 タワー | 「Dual encoder」 | 共有次元射影ヘッドで終わる別々の画像・テキスト Encoder |
| ゼロショット | 「タスク固有訓練なし」 | 推論時にテキストで記述したクラスに分類、ラベル不要 |
| 温度 / logit_scale | 「τ」 | softmax 前に類似度行列をスケールする学習可能スカラー |
| プロンプトテンプレート | 「`a photo of a {}`」 | クラス名の自然言語ラッパー、複数平均でゼロショット精度向上 |
| CLIP | 「画像+テキストモデル」 | 2021 OpenAI モデル、2026 年の業界語彙 |
| SigLIP | 「Sigmoid CLIP」 | softmax をペア別 sigmoid に置換、小バッチでよりよく訓練 |
| OpenCLIP | 「オープン再現」 | LAION 上のコミュニティ CLIP、オープンソース本番デフォルト |
| VLM | 「Vision-Language Model」 | CLIP 系 Encoder + LLM、画像質問応答 |

---

# さらに学ぶ

- Radford et al. (2021): [CLIP](https://arxiv.org/abs/2103.00020) — 原論文
- Zhai et al. (2023): [SigLIP](https://arxiv.org/abs/2303.15343) — Sigmoid 損失
- [OpenCLIP GitHub](https://github.com/mlfoundations/open_clip) — コミュニティコードベース
- [DINOv2 vs CLIP vs MAE 比較](https://huggingface.co/blog/dinov2) — HF ガイド、用途別比較
