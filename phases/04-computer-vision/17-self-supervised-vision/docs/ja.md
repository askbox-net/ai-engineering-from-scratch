---
title: "自己教師あり Vision — SimCLR・DINO・MAE"
subtitle: "ラベルは教師あり Vision のボトルネック。自己教師あり事前学習でラベルを取り除く：1 億枚の無ラベル画像で特徴を学び、1 万枚のラベル付きで fine-tune"
author: "AI Engineering from Scratch — Phase 4 / Lesson 17"
lang: ja
---

# はじめに — ラベルの代わりに何を最適化するか

教師あり ImageNet は 130 万枚のラベル付き画像、**アノテーションコスト推定 $10M**。医療・産業データセットはより小規模でラベル付けがさらに高価。あらゆる Vision チームが問います：**安価な無ラベルデータで事前学習し、小規模ラベル集合で fine-tune できないか？**

**自己教師あり学習（SSL）がその答え**。LAION や JFT で訓練された現代の SSL ViT は、fine-tune 後に**教師あり ImageNet 精度に到達か上回り**ます。さらに**下流タスク（検出・セグメンテーション・深度）への転移性能が教師あり事前学習より良い**。DINOv2（Meta 2023）と MAE（Meta 2022）が現在の本番デフォルト。

概念的シフト：**Pretext task**（モデルが訓練される作業）は**下流タスクと同じである必要はない**。重要なのは「有用な特徴を学ぶよう強制すること」。グレースケール画像の色を予測・回転を分類・パッチをマスクして再構成——どれも機能した。スケールする 3 アプローチ：

1. **Contrastive 学習**
2. **Teacher-student 蒸留**
3. **Masked reconstruction**

ゴールは次の4つです。

- 3 つの主要 SSL ファミリー——Contrastive（SimCLR）・Teacher-student（DINO）・Masked reconstruction（MAE）——とそれぞれが何を最適化するか
- **InfoNCE 損失**をゼロから実装、なぜバッチサイズ 512 で機能し 32 で失敗するか
- MAE の **75% マスク率**が任意ではない理由、BERT の 15%（テキスト）との違い
- DINOv2 / MAE の ImageNet checkpoint を**線形プローブ**と**ゼロショット検索**で使う

---

# 1. 3 つの SSL ファミリー

```{=latex}
\begin{center}
\begin{tikzpicture}[scale=0.65, font=\scriptsize,
  imgbox/.style={draw, fill=gray!10, minimum height=6mm, minimum width=8mm, font=\tiny},
  enc/.style={draw, rounded corners=2pt, fill=blue!15, minimum height=7mm, minimum width=14mm, font=\tiny, align=center},
  loss/.style={draw, rounded corners=2pt, fill=red!15, minimum height=8mm, minimum width=20mm, font=\tiny, align=center}
]
  % ===== (a) Contrastive: SimCLR =====
  \node[font=\bfseries, blue!70!black] at (-5.5, 7.5) {(a) Contrastive};
  \node[font=\tiny, gray] at (-5.5, 7.0) {SimCLR・MoCo・CLIP};

  \node[imgbox] (img_a) at (-7.5, 5.5) {画像};
  \node[imgbox, fill=blue!10] (v1_a) at (-9, 4) {view 1};
  \node[imgbox, fill=blue!10] (v2_a) at (-6, 4) {view 2};
  \node[enc] (enc_a) at (-7.5, 2.5) {Encoder};
  \node[imgbox, fill=blue!20] (z1_a) at (-9, 1) {$z_1$};
  \node[imgbox, fill=blue!20] (z2_a) at (-6, 1) {$z_2$};

  \draw[->] (img_a) -- node[left, font=\tiny]{aug} (v1_a);
  \draw[->] (img_a) -- node[right, font=\tiny]{aug} (v2_a);
  \draw[->] (v1_a) -- (enc_a);
  \draw[->] (v2_a) -- (enc_a);
  \draw[->] (enc_a) -- (z1_a);
  \draw[->] (enc_a) -- (z2_a);

  % 正例引き付け、負例離し
  \draw[<->, green!50!black, thick] (z1_a) -- node[below, font=\tiny]{近く} (z2_a);
  \node[font=\tiny, red!70!black, align=center] at (-7.5, -0.2)
    {他バッチの $z$ は\\\textbf{遠ざける}};
  \node[loss] at (-7.5, -1.4) {InfoNCE 損失};

  % ===== (b) Teacher-Student: DINO =====
  \node[font=\bfseries, orange!80!black] at (0, 7.5) {(b) Teacher-Student};
  \node[font=\tiny, gray] at (0, 7.0) {DINO・BYOL・iBOT};

  \node[imgbox] (img_b) at (0, 5.5) {画像};
  \node[imgbox, fill=orange!10] (v1_b) at (-1.5, 4) {view 1};
  \node[imgbox, fill=orange!10] (v2_b) at (1.5, 4) {view 2};
  \node[enc, fill=orange!20] (student) at (-1.5, 2.5) {Student};
  \node[enc, fill=orange!30] (teacher) at (1.5, 2.5) {Teacher\\\tiny (EMA)};
  \node[imgbox, fill=orange!20] (out_s) at (-1.5, 1) {$\text{out}_s$};
  \node[imgbox, fill=orange!30] (out_t) at (1.5, 1) {$\text{out}_t$};

  \draw[->] (img_b) -- (v1_b);
  \draw[->] (img_b) -- (v2_b);
  \draw[->] (v1_b) -- (student);
  \draw[->] (v2_b) -- (teacher);
  \draw[->] (student) -- (out_s);
  \draw[->] (teacher) -- (out_t);

  % EMA 矢印
  \draw[->, dashed, gray!70] (student.east) to[bend left=30]
    node[above, font=\tiny]{EMA} (teacher.west);

  \draw[<->, green!50!black, thick] (out_s) -- node[below, font=\tiny]{match} (out_t);
  \node[loss] at (0, -1.4) {Cross-Entropy\\(centering + sharpening)};

  % ===== (c) Masked Reconstruction: MAE =====
  \node[font=\bfseries, green!50!black] at (5.5, 7.5) {(c) Masked Reconstruction};
  \node[font=\tiny, gray] at (5.5, 7.0) {MAE・BEiT・SimMIM};

  % 画像をパッチグリッドで表現（一部マスク）
  \node[font=\tiny] at (5.5, 5.7) {画像（パッチグリッド）};
  \foreach \i in {0,1,2,3} {
    \foreach \j in {0,1,2,3} {
      \pgfmathsetmacro{\xx}{4.2 + \j * 0.45}
      \pgfmathsetmacro{\yy}{5.5 - \i * 0.45}
      \pgfmathtruncatemacro{\hide}{rand}
      \ifnum\hide<0
        \fill[gray!50] (\xx, \yy) rectangle (\xx+0.4, \yy+0.4);
      \else
        \fill[green!20] (\xx, \yy) rectangle (\xx+0.4, \yy+0.4);
      \fi
      \draw[gray!50] (\xx, \yy) rectangle (\xx+0.4, \yy+0.4);
    }
  }
  % 強制的に 75% グレー（マスク）+ 25% 緑（可視）に
  % 上書きパッチを描画
  \foreach \px/\py in {0/0, 1/0, 2/0, 0/1, 2/1, 3/1, 0/2, 1/2, 3/2, 1/3, 2/3, 3/3} {
    \pgfmathsetmacro{\xx}{4.2 + \px * 0.45}
    \pgfmathsetmacro{\yy}{5.5 - \py * 0.45}
    \fill[gray!50] (\xx, \yy) rectangle (\xx+0.4, \yy+0.4);
    \draw[gray!50] (\xx, \yy) rectangle (\xx+0.4, \yy+0.4);
  }
  \foreach \px/\py in {3/0, 1/1, 2/2, 0/3} {
    \pgfmathsetmacro{\xx}{4.2 + \px * 0.45}
    \pgfmathsetmacro{\yy}{5.5 - \py * 0.45}
    \fill[green!30] (\xx, \yy) rectangle (\xx+0.4, \yy+0.4);
    \draw[gray!50] (\xx, \yy) rectangle (\xx+0.4, \yy+0.4);
  }
  \node[font=\tiny, anchor=west] at (6.4, 5.5) {緑 = 可視 (25\%)};
  \node[font=\tiny, anchor=west] at (6.4, 5.0) {灰 = マスク (75\%)};

  \node[enc, fill=green!20] (enc_c) at (5.5, 3) {Encoder\\\tiny (可視のみ)};
  \node[enc, fill=green!30] (dec_c) at (5.5, 1) {Decoder};

  \draw[->] (5.5, 4.0) -- (enc_c);
  \draw[->] (enc_c) -- (dec_c);

  \node[loss] at (5.5, -1.4) {MSE on\\マスク済みパッチ};
  \draw[->] (dec_c) -- (5.5, -0.5);

  % 全体キャプション
  \node[font=\tiny, gray, align=center] at (0, -3.0)
    {(a) 同一画像の 2 augmented view を近づけ、他画像を遠ざける（負例必須、大バッチ要）\\
     (b) Student が Teacher（自身の EMA）の出力を模倣、明示的な負例なし\\
     (c) 75\% パッチをマスク、可視 25\% からマスク部分を再構成};
\end{tikzpicture}
\end{center}
```

**読み方**（3 ファミリーの並列）：

- **(a) Contrastive（青、SimCLR）**：1 画像から 2 view → Encoder → $z_1, z_2$。**$z_1$ と $z_2$ を近づけ、他バッチの $z$ を遠ざける**。負例必須、大バッチ要
- **(b) Teacher-Student（橙、DINO）**：Student と Teacher（Student の EMA）が 2 view を処理。**出力をマッチさせる**。明示的負例なし
- **(c) Masked Reconstruction（緑、MAE）**：パッチの **75% をマスク**、可視 25% を Encoder へ、Decoder がマスク領域を再構成

---

# 2. Contrastive 学習（SimCLR） — InfoNCE

1 画像、2 つのランダム拡張、2 つの view。両方を同じ Encoder + 射影ヘッドに通す。
損失：「この 2 埋め込みは近い」「この埋め込みはバッチ内の他全埋め込みから遠い」。

正例対 $(z_i, z_j)$、バッチ内 $2N$ view に対する **InfoNCE 損失**：

$$
\mathcal{L}_{ij} = -\log \frac{\exp(\text{sim}(z_i, z_j) / \tau)}{\sum_{k \neq i} \exp(\text{sim}(z_i, z_k) / \tau)}
$$

- $\text{sim}$ = cosine similarity
- $\tau$ = 温度（標準 0.1）

**多くの負例が必要**——SimCLR はバッチ 512〜8192 が必要。**MoCo は過去バッチの momentum queue** を導入して負例数とバッチサイズを切り離した。

---

# 3. Teacher-Student（DINO）

同じアーキテクチャの 2 ネット：**Student** と **Teacher**。Teacher は Student の **EMA**（指数移動平均）。両方が augmented view を見る。Student の出力が Teacher の出力と一致するよう訓練——**明示的な負例なし**。

$$
\mathcal{L} = \text{CE}(\text{student}(v_1), \text{teacher}(v_2)) + \text{CE}(\text{student}(v_2), \text{teacher}(v_1))
$$

$$
\theta_{\text{teacher}} \leftarrow m \theta_{\text{teacher}} + (1 - m) \theta_{\text{student}}, \quad m \approx 0.996
$$

**「定数を予測する」崩壊を防ぐ仕掛け**：

- **Centering**：Teacher 出力から次元別平均を引く——1 次元が支配するのを防ぐ
- **Sharpening**：小さな温度で割る——一様分布への崩壊を防ぐ

DINO を 1.42 億枚のキュレート画像でスケールしたのが **DINOv2**。**2026 年現在、汎用画像特徴の SOTA**——ゼロショット検索と密予測で。

---

# 4. Masked Reconstruction（MAE）

ViT 入力のパッチの **75% をマスク**。**可視 25% のみを Encoder に通す**。小さな Decoder が Encoder 出力 + マスク位置の mask token を受け取り、**マスクパッチのピクセルを再構成**。

```
Encoder:  可視 25% のパッチ → 特徴
Decoder:  特徴 + マスク位置の mask token → 再構成ピクセル
損失:     マスクパッチのみで MSE
```

## MAE を機能させる設計選択

1. **75% マスク率（高い）**——Encoder に意味的特徴を学ばせる。25% 再構成は近傍ピクセルが強相関で**CNN でも解ける** = 簡単すぎる
2. **非対称 Encoder/Decoder**——大 ViT Encoder は可視のみ、小 Decoder（8 層・512 次元）が再構成。BEiT より 3 倍速い事前学習
3. **ピクセル空間再構成ターゲット**——BEiT のトークン化ターゲットより単純で ViT で機能

事前学習後は **Decoder を捨て、Encoder が特徴抽出器**になる。

## なぜ 75% で 15% ではない

BERT はトークンの 15% をマスク、MAE はパッチの 75% をマスク。**情報密度が違うから**：

- 自然言語：トークンあたり高エントロピー。15% マスクでも各位置に多数の妥当な補完がある——難しい
- 画像パッチ：低エントロピー。マスクされていない近傍がマスクパッチをほぼ正確に決定する。**意味理解を要求するためには積極的にマスク**

75% でようやく単純な空間外挿で解けず、Encoder が画像内容を表現せざるを得ない。

---

# 5. 線形プローブ評価

SSL 事前学習後、標準評価は**線形プローブ**：Encoder を凍結、ImageNet ラベルで線形分類器 1 層を訓練。Top-1 精度を報告：

| モデル | 線形プローブ精度 | 年 |
|---|---|---|
| SimCLR ResNet-50 | ~71% | 2020 |
| DINO ViT-S/16 | ~77% | 2021 |
| MAE ViT-L/16 | ~76% | 2022 |
| **DINOv2 ViT-g/14** | **~86%** | **2023** |

**線形プローブは特徴品質の純粋な尺度**。Fine-tuning は通常 2〜5 ポイント上がるが、ヘッド再訓練の効果も混じる。

---

# Build It — 実装

## 2-view 拡張パイプライン

```python
import torch
import torchvision.transforms as T

two_view_train = lambda: T.Compose([
    T.RandomResizedCrop(96, scale=(0.2, 1.0)),
    T.RandomHorizontalFlip(),
    T.ColorJitter(0.4, 0.4, 0.4, 0.1),
    T.RandomGrayscale(p=0.2),
    T.ToTensor(),
])

class TwoViewDataset(torch.utils.data.Dataset):
    def __init__(self, base):
        self.base = base
        self.aug = two_view_train()
    def __len__(self): return len(self.base)
    def __getitem__(self, i):
        img, _ = self.base[i]
        return self.aug(img), self.aug(img)                              # 2 つの独立 view
```

`__getitem__` は同じ画像の 2 つの拡張 view を返す。**ラベル不要**。

## InfoNCE 損失

```python
import torch.nn.functional as F

def info_nce(z1, z2, tau=0.1):
    """z1, z2: (N, D) L2 正規化済み"""
    N, _ = z1.shape
    z = torch.cat([z1, z2], dim=0)                                       # (2N, D)
    sim = z @ z.T / tau                                                   # (2N, 2N)

    # 自分自身との類似度を除外
    mask = torch.eye(2 * N, dtype=torch.bool, device=z.device)
    sim = sim.masked_fill(mask, float("-inf"))

    # ターゲット：z1[i] のペアは z2[i] = index N+i
    targets = torch.cat([torch.arange(N, 2*N), torch.arange(0, N)]).to(z.device)
    return F.cross_entropy(sim, targets)
```

呼び出し前に L2 正規化。$\tau = 0.1$ が SimCLR デフォルト。

## InfoNCE 動作確認

```python
z1 = F.normalize(torch.randn(16, 32), dim=-1)
z2_same   = z1.clone()
z2_random = F.normalize(torch.randn(16, 32), dim=-1)
print(f"同一ペア: {info_nce(z1, z2_same).item():.3f}")                 # ≈ 0
print(f"ランダム: {info_nce(z1, z2_random).item():.3f}")               # ≈ log(31) ≈ 3.4
```

同一ペアは低損失、ランダムは $\log(2N - 1)$ 付近。

## MAE 風マスキング

```python
def random_mask_indices(num_patches, mask_ratio=0.75, seed=0):
    g = torch.Generator().manual_seed(seed)
    n_keep = int(num_patches * (1 - mask_ratio))
    perm = torch.randperm(num_patches, generator=g)
    return perm[:n_keep].sort().values, perm[n_keep:].sort().values

num_patches = 196
visible, masked = random_mask_indices(num_patches, mask_ratio=0.75)
print(f"可視: {len(visible)} / {num_patches}")                         # 49
print(f"マスク: {len(masked)} / {num_patches}")                         # 147
```

シンプル・高速・シードで決定的。本番 MAE はサンプル別マスクをバッチ化。

---

# Use It — DINOv2 と OpenCLIP

DINOv2 は **2026 年の本番標準**：

```python
import torch
from transformers import AutoImageProcessor, AutoModel

processor = AutoImageProcessor.from_pretrained("facebook/dinov2-base")
model = AutoModel.from_pretrained("facebook/dinov2-base").eval()

# ゼロショット検索用埋め込み
with torch.no_grad():
    inputs = processor(images=[pil_image], return_tensors="pt")
    outputs = model(**inputs)
    embedding = outputs.last_hidden_state[:, 0]                          # CLS トークン
```

768 次元埋め込みが**現代画像検索・密対応・ゼロショット転移パイプラインのバックボーン**。下流タスクへの fine-tuning は線形ヘッド以上必要なことは稀。

画像-テキスト埋め込みなら **SigLIP / OpenCLIP**（次レッスン）。MAE 風 fine-tuning なら `timm` が全 MAE checkpoint を配布。

---

# AIとのつながり

| 概念 | どこで使われるか |
|---|---|
| InfoNCE | CLIP・SimCLR・あらゆる contrastive モデル |
| EMA Teacher | DINO・BYOL・MoCo・LoRA-DPO の学習動態 |
| Masked Reconstruction | MAE・BEiT・VideoMAE・I-JEPA |
| DINOv2 | 画像検索・密対応・ロボット視覚の特徴抽出器 |
| 線形プローブ評価 | 全 SSL 論文の標準評価プロトコル |
| 表現崩壊対策（centering）| 自己教師ありモデル安定化の汎用テクニック |
| 75% マスク率 | I-JEPA・VideoMAE で同じ哲学 |

---

# 演習

1. **(易)** 整列良好な埋め込みで温度を下げると InfoNCE 損失が下がる、ランダム埋め込みで温度を下げると上がることを検証。$\tau \in [0.05, 0.1, 0.2, 0.5]$ vs 損失のプロットを作成。
2. **(中)** DINO 風 centering バッファを実装。**centering なしでは Student が数エポックで定数ベクトルに崩壊**することを示せ。
3. **(難)** Lesson 10 の TinyUNet をバックボーンに使って CIFAR-100 で MAE を訓練。線形プローブ精度を 10/50/200 エポックで報告。**MAE 事前学習線形プローブ**が同じ 1,000 画像サブセットでのスクラッチ教師あり線形プローブに勝つことを示せ。

---

# 用語集

| 用語 | よく言われる説明 | 本当の意味 |
|---|---|---|
| 自己教師あり | 「ラベルなし」 | 無ラベルデータから有用表現を生む pretext task |
| Pretext task | 「偽のタスク」 | SSL の訓練目的（パッチ再構成・view マッチング）、事前学習後に破棄 |
| 線形プローブ | 「凍結 Encoder + 線形ヘッド」 | SSL 標準評価：凍結特徴の上に線形分類器のみ訓練 |
| InfoNCE | 「Contrastive 損失」 | cosine 類似度の softmax、正例対がターゲットクラス、他全てが負例 |
| EMA Teacher | 「移動平均 Teacher」 | 重みが Student の指数移動平均の Teacher、BYOL・MoCo・DINO で使用 |
| マスク率 | 「パッチ隠蔽割合」 | MAE で隠すパッチの割合、Vision で 75%、Text で 15% |
| 表現崩壊 | 「定数出力」 | SSL 失敗：Encoder が全入力で定数を出力。centering・sharpening・負例で防ぐ |
| DINOv2 | 「本番 SSL バックボーン」 | Meta の 2023 自己教師あり ViT、2026 年の汎用画像特徴最強 |

---

# さらに学ぶ

- Chen et al. (2020): [SimCLR](https://arxiv.org/abs/2002.05709) — Contrastive 学習のリファレンス
- Caron et al. (2021): [DINO](https://arxiv.org/abs/2104.14294) — Momentum・centering・sharpening の Teacher-Student
- He et al. (2022): [MAE](https://arxiv.org/abs/2111.06377) — ViT の masked autoencoder 事前学習
- Oquab et al. (2023): [DINOv2](https://arxiv.org/abs/2304.07193) — 本番特徴へ SSL ViT をスケール
