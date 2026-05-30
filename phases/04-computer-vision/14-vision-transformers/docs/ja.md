---
title: "Vision Transformer (ViT)"
subtitle: "画像をパッチに切り、各パッチを単語のように扱い、標準 Transformer を走らせる。それだけ"
author: "AI Engineering from Scratch — Phase 4 / Lesson 14"
lang: ja
---

# はじめに — 「畳み込みが必須」を覆した論文

10 年間、**畳み込み = コンピュータビジョン**でした。CNN は強い帰納バイアス（局所性・並進同変性）を持ち、誰も置き換え可能だと思わなかった。
その後 Dosovitskiy ら（2020）が示しました——**畳み込み機構を一切使わず、平坦化した画像パッチに普通の Transformer を当てるだけで**、最良の CNN に並ぶか勝てる、と。

ただし「**規模次第**」。ViT を ImageNet-1k で訓練すると ResNet に負ける。ImageNet-21k や JFT-300M で事前学習 → ImageNet-1k で fine-tune で**勝つ**。結論：「Transformer は有用な事前知識を欠くが、十分なデータがあれば学べる」。

後続研究（DeiT・MAE・DINO）が示したのは、**正しい訓練レシピ**（強い拡張・自己教師あり事前学習・蒸留）があれば**小データでも ViT は訓練可能**ということ。

2026 年現在、エッジでは純 CNN が依然競合（ConvNeXt 最強）ですが、他はほぼ Transformer 支配：

- **セグメンテーション**：Mask2Former・SegFormer
- **検出**：DETR・RT-DETR
- **マルチモーダル**：CLIP・SigLIP
- **動画**：VideoMAE・VJEPA

**ViT ブロック構造こそ知るべき形**です。

ゴールは次の4つです。

- パッチ埋め込み・学習可能位置埋め込み・CLS トークン・Transformer エンコーダブロックをゼロから実装、最小 ViT を構築
- ViT が**大規模事前学習データを必要としそう**だった理由と、**DeiT/MAE がそれを覆した**経緯
- ViT・Swin・ConvNeXt の**アーキテクチャ事前知識**の対比（なし・局所窓 attention・Conv バックボーン）
- `timm` で pretrained ViT を小データセットに fine-tune（線形プローブ / 通常 fine-tune）

---

# 1. ViT のパイプライン全体

```{=latex}
\begin{center}
\begin{tikzpicture}[scale=0.65, font=\scriptsize,
  imgbox/.style={draw, fill=blue!15, minimum height=22mm, minimum width=22mm, font=\scriptsize, align=center},
  patch/.style={draw, fill=blue!10, minimum height=4mm, minimum width=4mm, font=\tiny},
  tok/.style={draw, fill=blue!20, minimum height=6mm, minimum width=8mm, font=\tiny},
  cls/.style={draw, fill=red!20, minimum height=6mm, minimum width=8mm, font=\tiny\bfseries},
  op/.style={draw, rounded corners=2pt, minimum height=9mm, minimum width=24mm, font=\scriptsize, align=center}
]
  % ===== ステップ 1: 入力画像 =====
  \node[font=\bfseries] at (0, 6.5) {(1) 入力画像};
  \node[font=\tiny, gray] at (0, 6.0) {3 × 224 × 224};
  \node[imgbox] (img) at (0, 4) {};
  % グリッド線（14×14 パッチを示唆）
  \foreach \i in {1, 2, 3, 4, 5, 6} {
    \draw[white, thin] (-1.1 + \i*0.32, 5.1) -- (-1.1 + \i*0.32, 2.9);
    \draw[white, thin] (-1.1, 5.1 - \i*0.32) -- (1.1, 5.1 - \i*0.32);
  }

  % 矢印: 画像 → パッチ化
  \draw[->, very thick] (1.3, 4) -- (3.3, 4);
  \node[font=\tiny, gray] at (2.3, 4.4) {Conv 16×16};
  \node[font=\tiny, gray] at (2.3, 3.6) {stride 16};

  % ===== ステップ 2: パッチグリッド =====
  \node[font=\bfseries] at (4.5, 6.5) {(2) パッチグリッド};
  \node[font=\tiny, gray] at (4.5, 6.0) {14 × 14 = 196 パッチ};
  \foreach \i in {0,1,2,3} {
    \foreach \j in {0,1,2,3} {
      \pgfmathsetmacro{\xx}{3.5 + \j*0.5}
      \pgfmathsetmacro{\yy}{5.0 - \i*0.5}
      \node[patch] at (\xx, \yy) {};
    }
  }
  \node[font=\tiny, gray] at (4.5, 2.8) {…（実際 196 個）};

  % 矢印: パッチ → トークン
  \draw[->, very thick] (5.8, 4) -- (7.3, 4);
  \node[font=\tiny, gray] at (6.55, 4.4) {flatten};
  \node[font=\tiny, gray] at (6.55, 3.6) {+ project};

  % ===== ステップ 3: トークン系列 + CLS + 位置埋め込み =====
  \node[font=\bfseries] at (10, 6.5) {(3) トークン系列};
  \node[font=\tiny, gray] at (10, 6.0) {197 × 768};
  \node[cls] at (7.7, 4) {CLS};
  \foreach \i in {0, 1, 2, 3, 4, 5} {
    \pgfmathsetmacro{\xx}{8.5 + \i * 0.85}
    \node[tok] at (\xx, 4) {$p_{\i}$};
  }
  \node[font=\tiny] at (13.8, 4) {…};

  % 位置埋め込みを + で示す
  \node[font=\tiny, anchor=south] at (10.7, 4.5) {+ 学習可能位置埋め込み};

  % 矢印: トークン → Transformer
  \draw[->, very thick] (10.5, 3.4) -- (10.5, 2.4);

  % ===== ステップ 4: Transformer ブロック ×N =====
  \node[op, fill=yellow!20] (trans) at (10.5, 1.5) {Transformer エンコーダ × $N$\\\tiny (Self-Attention + MLP, Pre-LN)};

  \draw[->, very thick] (10.5, 0.9) -- (10.5, -0.1);

  % ===== ステップ 5: CLS を取り出して分類 =====
  \node[cls, fill=red!25] (cls_out) at (10.5, -0.6) {CLS 出力};
  \draw[->, very thick] (10.5, -1.1) -- (10.5, -2.0);

  \node[op, fill=green!20] (head) at (10.5, -2.5) {MLP 分類ヘッド};
  \draw[->, very thick] (10.5, -3.0) -- (10.5, -3.8);

  \node[font=\bfseries, fill=green!30, draw, rounded corners=2pt, inner sep=3pt]
    at (10.5, -4.0) {クラス logits};

  % キャプション
  \node[font=\tiny, gray, align=center] at (5, -3.0)
    {(1) 画像 → Conv 16×16 stride 16 でパッチ化\\
     (2) 14×14 = 196 パッチを (196, 768) のトークン系列に\\
     (3) CLS トークン先頭 + 学習可能位置埋め込みで (197, 768)\\
     (4) Transformer ブロックを $N$ 層通す\\
     (5) CLS 出力だけを分類器に\\\quad};
\end{tikzpicture}
\end{center}
```

**読み方**（5 ステップ）：

1. **(1) 入力**：3×224×224 の画像
2. **(2) パッチ化**：`Conv2d(3, 768, kernel=16, stride=16)` が 14×14 = 196 個の 16×16 パッチを 768 次元埋め込みに射影
3. **(3) トークン系列**：先頭に学習可能 **`[CLS]` トークン**、各位置に**学習可能位置埋め込み**を加算 → (197, 768)
4. **(4) Transformer エンコーダ**：12 層（ViT-B）の Self-Attention + MLP（Pre-LN）
5. **(5) 分類**：`[CLS]` 出力ベクトル 1 個だけを MLP 分類ヘッドへ

7 ステップ。**パッチ → トークン → attention → 分類器**。あらゆる変種（DeiT・Swin・ConvNeXt・MAE 事前学習）は**そのうち 1〜2 個を変えるだけで残りは同じ**。

---

# 2. パッチ埋め込み — 最初の Conv が秘密

カーネル 16・ストライド 16 で **パッチ化と線形射影を 1 ステップで**：

```
入力:  (3, 224, 224)
Conv (3 → 768, k=16, s=16, padding=0):
出力: (768, 14, 14)
空間 flatten: (196, 768)
```

196 パッチ = **196 トークン**。各トークン次元は **768**（ViT-B）、1024（ViT-L）、1280（ViT-H）。

---

# 3. CLS トークンと位置埋め込み

**`[CLS]` トークン**：学習可能ベクトル 1 つを系列先頭に追加：

```
tokens = [CLS; patch_1; patch_2; ...; patch_196]      shape (197, 768)
```

$N$ Transformer ブロック後、**`[CLS]` 出力 = 画像全体の表現**。分類ヘッドはこの 1 ベクトルだけを読む。

**位置埋め込み**：Transformer は空間位置の概念を持たないので、全トークンに**学習可能ベクトル**を加える：

```
tokens = tokens + learned_pos_embedding              # (197, 768)
```

モデルパラメータとして勾配で 2D 画像構造に適応。Sinusoidal 2D も存在するが実用では稀。

---

# 4. Transformer エンコーダブロック

標準。Multi-Head Self-Attention・MLP・残差接続・**Pre-LayerNorm**：

$$
x \leftarrow x + \text{MSA}(\text{LN}(x))
$$
$$
x \leftarrow x + \text{MLP}(\text{LN}(x))
$$

MLP は 2 層 GELU：`Linear(d → 4d) → GELU → Linear(4d → d)`。
**ViT-B/16 は 12 ブロック・12 ヘッド・8,600 万パラメータ**。

## なぜ Pre-LN

初期の Transformer は Post-LN（`x = LN(x + sublayer(x))`）で、Warmup なしでは 6〜8 層を超えて訓練できなかった。**Pre-LN（`x = x + sublayer(LN(x))`）で深いネットが Warmup なしで安定**。**全 ViT と全現代 LLM が Pre-LN**。

## パッチサイズのトレードオフ

| パッチ | トークン数 | 特徴 |
|---|---|---|
| 16×16 | 196 | 標準 |
| 32×32 | 49 | 速いが空間詳細少 |
| 8×8 | 784 | 細かいが attention $O(n^2)$ が爆発 |
| SwinV2 4×4 | 階層窓 | 局所性を残しつつ細粒度 |

**大パッチ = 少トークン = 速い**、詳細とのトレードオフ。

---

# 5. DeiT — 小データで ViT を訓練するレシピ

オリジナル ViT は JFT-300M が必要だった。**DeiT (Touvron ら 2020)** は **ImageNet-1k 単独**で ViT-B を **81.8% top-1** へ。4 つの変更：

1. **強い拡張**：RandAugment・Mixup・CutMix・Random Erasing
2. **Stochastic Depth**：訓練中にブロックを丸ごとランダムドロップ
3. **Repeated Augmentation**：同画像を 1 バッチ内で 3 回サンプル
4. **CNN 教師蒸留**（オプション、精度をさらに押し上げ）

**現代の ViT 訓練レシピは全て DeiT の子孫**。

---

# 6. Swin vs ConvNeXt

| アーキテクチャ | 特徴 |
|---|---|
| **Swin** (Liu ら 2021) | 窓ベース attention。各ブロックが局所窓内で attend、交互ブロックで窓をシフトして情報を混合。**CNN らしい局所性を attention に持ち込む** |
| **ConvNeXt** (Liu ら 2022) | Swin のアーキ選択（depthwise Conv・LayerNorm・GELU・反転ボトルネック）を取り入れて再設計した CNN。**「attention vs Conv」ではなく「現代訓練レシピ + アーキ」**であることを示した |

2026 年現在、ConvNeXt-V2・Swin-V2 とも本番グレード。選択は推論スタック次第（ConvNeXt はエッジコンパイルが良い）と事前学習コーパス。

---

# 7. MAE 事前学習

**Masked Autoencoder (He ら 2022)**：

1. パッチの **75% をランダムマスク**
2. エンコーダは**可視 25% のみ**を処理
3. 小さなデコーダがエンコーダ出力からマスクパッチを再構成

事前学習後、**デコーダを捨て、エンコーダを fine-tune**。**ImageNet-1k 単独**で ViT を訓練可能にし、SOTA を達成、現代の自己教師ありレシピのデフォルト。

---

# Build It — 最小 ViT を実装

## パッチ埋め込み

```python
import torch, torch.nn as nn

class PatchEmbedding(nn.Module):
    def __init__(self, in_channels=3, patch_size=16, dim=192, image_size=64):
        super().__init__()
        assert image_size % patch_size == 0
        self.proj = nn.Conv2d(in_channels, dim, kernel_size=patch_size, stride=patch_size)
        self.num_patches = (image_size // patch_size) ** 2

    def forward(self, x):
        x = self.proj(x)
        return x.flatten(2).transpose(1, 2)             # (N, num_patches, dim)
```

Conv 1 つ・flatten 1 つ・transpose 1 つ。**画像→トークンステップの全て**。

## Transformer ブロック（Pre-LN）

```python
class Block(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4, dropout=0.0):
        super().__init__()
        self.ln1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.ln2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * mlp_ratio), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(dim * mlp_ratio, dim), nn.Dropout(dropout),
        )

    def forward(self, x):
        a, _ = self.attn(self.ln1(x), self.ln1(x), self.ln1(x), need_weights=False)
        x = x + a
        x = x + self.mlp(self.ln2(x))
        return x
```

`nn.MultiheadAttention` がヘッド分割・スケール内積・出力射影を全部やる。`batch_first=True` で形状は `(N, seq, dim)`。

## 最小 ViT

```python
class ViT(nn.Module):
    def __init__(self, image_size=64, patch_size=16, in_channels=3,
                 num_classes=10, dim=192, depth=6, num_heads=3, mlp_ratio=4):
        super().__init__()
        self.patch = PatchEmbedding(in_channels, patch_size, dim, image_size)
        num_patches = self.patch.num_patches
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, dim))
        self.blocks = nn.ModuleList([Block(dim, num_heads, mlp_ratio) for _ in range(depth)])
        self.ln = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, num_classes)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)

    def forward(self, x):
        x = self.patch(x)                               # (N, num_patches, dim)
        cls = self.cls_token.expand(x.size(0), -1, -1)
        x = torch.cat([cls, x], dim=1)                  # (N, num_patches+1, dim)
        x = x + self.pos_embed
        for blk in self.blocks:
            x = blk(x)
        x = self.ln(x[:, 0])                            # ← CLS 出力だけ
        return self.head(x)

vit = ViT(image_size=64, patch_size=16, num_classes=10, dim=192, depth=6, num_heads=3)
x = torch.randn(2, 3, 64, 64)
print(f"output: {vit(x).shape}")                       # (2, 10)
print(f"params: {sum(p.numel() for p in vit.parameters()):,}")   # ~2.8M
```

**約 280 万パラメータ**——CPU で実行可能な tiny ViT。実 ViT-B は `dim=768, depth=12, num_heads=12` で 8,600 万。

---

# Use It — `timm`

`timm` は全 ViT 変種を ImageNet pretrained で配布。1 行：

```python
import timm

model = timm.create_model("vit_base_patch16_224", pretrained=True, num_classes=10)
```

**2026 年の Vision Transformer 本番デフォルト**。ViT・DeiT・Swin・Swin-V2・ConvNeXt・ConvNeXt-V2・MaxViT・MViT・EfficientFormer・他多数を同一 API で。

**マルチモーダル**（画像 + テキスト）には `transformers` の CLIP・SigLIP・BLIP-2・LLaVA——すべての画像エンコーダは ViT 系。

---

# AIとのつながり

| 概念 | どこで使われるか |
|---|---|
| ViT パッチ埋め込み | CLIP・SigLIP・LLaVA——マルチモーダル基盤の中核 |
| CLS トークン | あらゆる Transformer 分類器、文埋め込みの BERT も同じパターン |
| 学習可能位置埋め込み | ViT・BERT、長さ可変なら sinusoidal/RoPE が主流 |
| Pre-LN | 全現代 LLM の標準（GPT・LLaMA・Mistral） |
| Swin | 検出・セグメンテーション（Mask2Former・SwinIR）|
| ConvNeXt | エッジ推論、CNN の現代版王者 |
| MAE / DINO | 自己教師あり画像事前学習の標準 |
| DETR / RT-DETR | Transformer ベースの物体検出 |

---

# 演習

1. **(易)** 上の tiny ViT を通る全中間テンソルの形状を表示。確認：入力 `(N, 3, 64, 64)` → パッチ `(N, 16, 192)` → CLS 付き `(N, 17, 192)` → 分類器入力 `(N, 192)` → 出力 `(N, num_classes)`。
2. **(中)** `timm` の pretrained ViT-S/16 を Lesson 4 の合成 CIFAR データセットで fine-tune。ResNet-18 と訓練時間・最終精度を比較。
3. **(難)** tiny ViT に **MAE 事前学習**を実装：パッチの 75% をマスク、エンコーダ + 小デコーダでマスクパッチを再構成。事前学習前後の合成データへの**線形プローブ精度**を比較。

---

# 用語集

| 用語 | よく言われる説明 | 本当の意味 |
|---|---|---|
| パッチ埋め込み | 「最初の Conv」 | `kernel = stride = patch_size` の Conv、画像をトークングリッドに |
| CLS トークン | 「`[CLS]`」 | トークン系列先頭に追加する学習可能ベクトル、最終出力が画像表現 |
| 位置埋め込み | 「学習可能位置」 | 各トークンに加える学習可能ベクトル、パッチ位置を Transformer に伝える |
| Pre-LN | 「サブ層前に LN」 | 安定 Transformer：`x + sublayer(LN(x))`、Post-LN より深く訓練可 |
| Multi-Head Attention | 「並列 attention」 | num_heads 個の独立部分空間に分割して attention、後で結合 |
| ViT-B/16 | 「Base, patch 16」 | 標準サイズ：dim=768, depth=12, heads=12, patch=16, image=224、~86M params |
| DeiT | 「Data-efficient ViT」 | ImageNet-1k 単独で訓練、大規模事前学習が不要であることを証明 |
| MAE | 「Masked Autoencoder」 | 75% パッチをマスクして再構成事前学習、現代 ViT の支配的レシピ |

---

# さらに学ぶ

- Dosovitskiy et al. (2020): [An Image is Worth 16x16 Words](https://arxiv.org/abs/2010.11929) — ViT 原論文
- Touvron et al. (2020): [DeiT: Data-efficient Image Transformers](https://arxiv.org/abs/2012.12877) — ImageNet-1k 単独で ViT 訓練
- He et al. (2022): [Masked Autoencoders are Scalable Vision Learners](https://arxiv.org/abs/2111.06377) — MAE 事前学習
- [timm 公式ドキュメント](https://huggingface.co/docs/timm) — 全 Vision Transformer の本番リファレンス
