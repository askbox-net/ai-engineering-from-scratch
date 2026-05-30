---
title: "転移学習とファインチューニング"
subtitle: "誰かが 100 万 GPU 時間をかけてエッジ・テクスチャ・物体パーツの見え方をネットに教えてくれた。それを借りてから自分の訓練を始めよう"
author: "AI Engineering from Scratch — Phase 4 / Lesson 05"
lang: ja
---

# はじめに — 「90% は他人が払った」

ResNet-50 を ImageNet で訓練するのに約 2,000 GPU 時間。**それを全タスクで毎回払えるチームはほぼいません**。実運用で出荷されるのは、**事前学習済みバックボーン + 新しいヘッド**（数百〜数千枚のタスク画像）で訓練したもの。

これは手抜きではありません。ImageNet 訓練済み CNN を解剖すると：

- **最初の Conv ブロック**：エッジと Gabor 風フィルタを学習
- **次の数ブロック**：テクスチャと単純なモチーフ
- **中盤ブロック**：物体パーツ
- **最終ブロック**：1,000 ImageNet カテゴリに見える組み合わせ

この階層の**最初の 90% は、医療画像・産業検査・衛星データ・あらゆる vision タスクへほぼ無変更で転移します**——自然界はエッジとテクスチャの語彙が限られているから。残り 10% があなたが訓練すべき部分。

転移を正しく行うには 3 つのバグが待っています：(1) 凍結を解いた層の lr が高すぎて事前学習特徴を破壊、(2) 凍結しすぎて情報を絞りすぎる、(3) BatchNorm の移動平均が小さなデータセットに引きずられて崩壊。本レッスンでは各々を意図的に体験させます。

ゴールは次の4つです。

- **特徴抽出**と**ファインチューニング**の違いを理解し、データセットサイズ・ドメイン距離・計算予算でどちらを使うか判断する
- 事前学習バックボーンをロード、ヘッドを差し替え、ヘッドだけ訓練して動くベースラインを **20 行以下**で作る
- 段階的に層を解凍する**discriminative LR**で、汎用的な早期特徴は小さな更新、タスク特化の後期特徴は大きな更新を与える
- 3 つのよくある失敗を診断：解凍ブロックの過大 lr による**特徴ドリフト**、小データで BN 統計が崩壊、**破滅的忘却**

---

# 1. 特徴抽出 vs ファインチューニング

| データサイズ | ドメイン距離 | レシピ |
|---|---|---|
| < 1k 画像 | ImageNet に近い | バックボーン凍結、ヘッドのみ訓練 |
| 1k–10k | 近い | 最初の 2–3 ステージ凍結、残りを fine-tune |
| 10k–100k | 任意 | 全層 fine-tune、discriminative LR 適用 |
| 100k+ | 遠い | 全層 fine-tune；ドメインが遠すぎればスクラッチ訓練を検討 |

「ImageNet に近い」とは、物体らしい内容を持つ自然 RGB 写真。**医療 CT・衛星・顕微鏡は遠いドメイン**——特徴は依然役立つが、より多くの層を適応させる必要があります。

## なぜ凍結が機能するか

CNN が ImageNet で学ぶ特徴は 1,000 カテゴリ向けに特化していません。**自然画像の統計**（特定方向のエッジ、テクスチャ、コントラスト、形状プリミティブ）に特化している——これは人間が名付けられるほぼ全ての視覚ドメインで安定。
ImageNet 訓練 ResNet を、バックボーン凍結＋線形ヘッドだけで CIFAR-10 にゼロショット適用しても **80%+ の精度**が出ます——ヘッドが「既に学習済みの特徴のどれをどう重み付けるか」を学ぶだけ。

---

# 2. Discriminative LR — 段階別学習率

解凍するなら、**早期層は遅く、後期層は速く**訓練。早期層は保つべき汎用特徴、後期層は大きく動かすべきタスク特化構造。

典型的なレシピ：

```
stage 0 (stem + first group): lr = base_lr / 100    ← ほぼ固定
stage 1:                       lr = base_lr / 10
stage 2:                       lr = base_lr / 3
stage 3 (last backbone):       lr = base_lr
head:                          lr = base_lr  （またはやや高め）
```

PyTorch では「optimizer に渡すパラメータグループのリスト」だけ。1 モデル・5 種類の lr・追加コードゼロ。

```{=latex}
\begin{center}
\begin{tikzpicture}[scale=0.85, font=\scriptsize]
  % 軸
  \draw[->, gray!60] (-0.1, 0) -- (9.5, 0) node[right]{深さ →};
  \draw[->, gray!60] (0, -0.1) -- (0, 5.0) node[above]{lr 倍率};

  % y 軸目盛（log スケール）
  \draw[gray!40] (0.05, 0.5) -- (-0.05, 0.5) node[left, font=\tiny]{$0.01\times$};
  \draw[gray!40] (0.05, 1.5) -- (-0.05, 1.5) node[left, font=\tiny]{$0.03\times$};
  \draw[gray!40] (0.05, 2.5) -- (-0.05, 2.5) node[left, font=\tiny]{$0.1\times$};
  \draw[gray!40] (0.05, 3.5) -- (-0.05, 3.5) node[left, font=\tiny]{$0.3\times$};
  \draw[gray!40] (0.05, 4.5) -- (-0.05, 4.5) node[left, font=\tiny]{$1.0\times$};
  \draw[gray!50, dashed] (0, 4.5) -- (9.3, 4.5);
  \node[font=\tiny, gray, anchor=west] at (9.35, 4.5) {base lr};

  % 6 つのステージのバー
  \def\barw{1.2}
  \fill[blue!50]   (0.5, 0) rectangle (0.5 + \barw, 0.5);
  \fill[blue!60]   (2.0, 0) rectangle (2.0 + \barw, 1.5);
  \fill[blue!70]   (3.5, 0) rectangle (3.5 + \barw, 2.5);
  \fill[blue!80]   (5.0, 0) rectangle (5.0 + \barw, 3.5);
  \fill[blue!90]   (6.5, 0) rectangle (6.5 + \barw, 4.5);
  \fill[green!60!black] (8.0, 0) rectangle (8.0 + \barw, 4.5);

  % ステージ名（バーの上）
  \node[font=\tiny, anchor=south] at (0.5 + \barw/2, 0.5) {$0.01\times$};
  \node[font=\tiny, anchor=south] at (2.0 + \barw/2, 1.5) {$0.03\times$};
  \node[font=\tiny, anchor=south] at (3.5 + \barw/2, 2.5) {$0.1\times$};
  \node[font=\tiny, anchor=south] at (5.0 + \barw/2, 3.5) {$0.3\times$};
  \node[font=\tiny, anchor=south] at (6.5 + \barw/2, 4.5) {$1.0\times$};
  \node[font=\tiny, anchor=south] at (8.0 + \barw/2, 4.5) {$1.0\times$};

  % ステージラベル（バーの下）
  \node[font=\tiny, anchor=north, align=center] at (0.5 + \barw/2, -0.1) {stem\\+conv1};
  \node[font=\tiny, anchor=north] at (2.0 + \barw/2, -0.1) {layer1};
  \node[font=\tiny, anchor=north] at (3.5 + \barw/2, -0.1) {layer2};
  \node[font=\tiny, anchor=north] at (5.0 + \barw/2, -0.1) {layer3};
  \node[font=\tiny, anchor=north] at (6.5 + \barw/2, -0.1) {layer4};
  \node[font=\tiny, anchor=north, font=\bfseries] at (8.0 + \barw/2, -0.1) {head};

  % グループ説明
  \draw[gray!50] (0.4, -1.0) -- (7.7, -1.0);
  \node[font=\tiny, anchor=north, gray] at (4.05, -1.0) {ImageNet で学習済み（早期＝汎用、後期＝特化）};
  \draw[gray!50] (7.95, -1.0) -- (9.2, -1.0);
  \node[font=\tiny, anchor=north, gray] at (8.6, -1.0) {新規（タスク特化）};

  % 結論
  \node[font=\tiny, gray, align=center] at (4.5, -2.0)
    {早期層ほど小さな lr で「動かさない」、後期層・ヘッドは大きな lr で「自由に学ぶ」\\
     stem は head の 100 分の 1、5 ステージで対数的に増加};
\end{tikzpicture}
\end{center}
```

**読み方**：

- 横軸：ネットの深さ（stem → layer1 → ... → layer4 → head）
- 縦軸：base lr に対する倍率（**対数スケール**）
- 早期層（青、左側）は lr を 100 分の 1 まで縮める——**「ほぼ動かさない」**
- 後期層と head（緑）は base lr 全力——**「自由に学ぶ」**

## Layer-wise LR Decay（Transformer 系）

ステージごとではなく**層ごとに**lr を $\text{decay}^{L-k}$ 倍するなめらか版。BEiT・DINOv2・ViT-B のファインチューニング標準：

$$
\text{lr}_k = \text{base\_lr} \cdot \text{decay}^{L - k}
$$

`decay = 0.75`、`L = 12` Transformer ブロックなら、最初のブロックは head の $0.75^{11} \approx 0.04$ 倍。**CNN ではステージ単位で十分**、Transformer fine-tune ではこの形が好まれます。

---

# 3. BatchNorm 問題

BN 層は `running_mean` と `running_var` を ImageNet で計算したまま持っています。タスクのピクセル分布が違えば（照明・センサー・色空間）、**これらは全部間違い**。優先順に 3 つの対処：

1. **BN を train モードでファインチューン**：他の重みと一緒に running 統計も更新。タスクデータが**5k 例以上**ならデフォルト選択。
2. **BN を eval モードで凍結**：ImageNet 統計を維持し、重みだけ訓練。データが小さく BN の移動平均がノイジーになるとき。
3. **BN を GroupNorm に置き換え**：移動平均問題を根絶。GPU あたりバッチが小さい検出・セグ用バックボーンの標準。

**これを間違うと、精度が 5〜15% 静かに落ちる**。

---

# 4. ヘッド設計

torchvision の各バックボーンには既存のヘッドが付いており、置き換えます：

```python
backbone.fc = nn.Linear(backbone.fc.in_features, num_classes)           # ResNet
backbone.classifier[1] = nn.Linear(..., num_classes)                    # EfficientNet, MobileNet
backbone.heads.head = nn.Linear(..., num_classes)                       # torchvision ViT
```

**小データセット**：単一線形層で十分。
**ドメイン距離が遠い**：`Linear → ReLU → Dropout → Linear` の隠れ層を 1 つ追加すると効くことがある。

---

# 5. 評価すべき 2 つの数字

転移学習では**スクラッチ訓練では追わない 2 つの数字**を追います：

- **Pretrained-only 精度**：バックボーン凍結＋ヘッドのみ訓練の精度。これがあなたの**床**。
- **Fine-tuned 精度**：同モデルを全層 fine-tune した精度。これがあなたの**天井**。

**Fine-tuned が pretrained-only を下回る**なら、lr か BN にバグがある。必ず両方を表示せよ。

---

# Build It — 実装で確認する

## バックボーンをロードして検査

```python
import torch, torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights

backbone = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
print("classifier head:", backbone.fc)
print("feature dim:    ", backbone.fc.in_features)
```

`ResNet18` は `conv1 → bn1 → layer1 → layer2 → layer3 → layer4 → fc` の構造。あらゆる torchvision 分類モデルが類似構造。

## 特徴抽出 — 凍結してヘッド差し替え

```python
def make_feature_extractor(num_classes=10):
    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    for p in model.parameters():
        p.requires_grad = False                                 # 全凍結
    model.fc = nn.Linear(model.fc.in_features, num_classes)     # 新規ヘッド（自動で requires_grad=True）
    return model

model = make_feature_extractor(num_classes=10)
trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
frozen    = sum(p.numel() for p in model.parameters() if not p.requires_grad)
print(f"trainable: {trainable:>10,}")    # ~5k（新規 fc のみ）
print(f"frozen:    {frozen:>10,}")       # ~11M
```

## Discriminative パラメータグループ

```python
def discriminative_param_groups(model, base_lr=1e-3, decay=0.3):
    stages = [
        ["conv1", "bn1"],
        ["layer1"], ["layer2"], ["layer3"], ["layer4"],
        ["fc"],
    ]
    groups = []
    for i, names in enumerate(stages):
        lr = base_lr * (decay ** (len(stages) - 1 - i))
        params = [p for n, p in model.named_parameters()
                  if any(n.startswith(k) for k in names)]
        if params:
            groups.append({"params": params, "lr": lr, "name": "_".join(names)})
    return groups

# 使用例
groups = discriminative_param_groups(model)
for g in groups:
    print(f"{g['name']:>10s}  lr={g['lr']:.2e}")
# conv1_bn1  lr=2.43e-06
# layer1     lr=8.10e-06
# layer2     lr=2.70e-05
# layer3     lr=9.00e-05
# layer4     lr=3.00e-04
# fc         lr=1.00e-03
```

`decay=0.3` で各ステージが次の 30%。`fc` が `base_lr`、`conv1` が `0.3^5 \approx 0.00243` 倍。極端に見えるが**経験的にうまくいく**。

## BN を凍結する補助関数

```python
def freeze_bn_stats(model):
    for m in model.modules():
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
            m.eval()                                       # running_mean/var を更新しない
            for p in m.parameters():
                p.requires_grad = False                    # gamma/beta も固定
    return model
```

各エポック頭の `model.train()` の**後**に呼ぶ——`train()` が全モジュールを訓練モードに戻すので、BN だけ逆戻ししたい。

## 全体のファインチューニングループ

```python
from torch.optim import SGD
from torch.optim.lr_scheduler import CosineAnnealingLR
import torch.nn.functional as F

def fine_tune(model, train_loader, val_loader, device, epochs=5, base_lr=1e-3, freeze_bn=False):
    model = model.to(device)
    groups = discriminative_param_groups(model, base_lr=base_lr)
    optimizer = SGD(groups, momentum=0.9, weight_decay=1e-4, nesterov=True)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs)

    for epoch in range(epochs):
        model.train()
        if freeze_bn:
            freeze_bn_stats(model)
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = F.cross_entropy(logits, y, label_smoothing=0.1)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        scheduler.step()

        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                correct += (model(x).argmax(-1) == y).sum().item()
                total += x.size(0)
        print(f"epoch {epoch}  val_acc {correct/total:.3f}")
    return model
```

5 エポックでこのレシピを CIFAR-10 に当てると、`ResNet18-IMAGENET1K_V1` が**ゼロショット線形プローブ ~70% → ファインチューン後 ~93%**。ヘッドだけだとどうやっても 86% 付近で頭打ち。

## 段階的解凍スケジュール

```python
def progressive_unfreeze_schedule(model):
    stages = ["layer4", "layer3", "layer2", "layer1"]

    def start():
        for p in model.parameters():
            p.requires_grad = False
        for p in model.fc.parameters():
            p.requires_grad = True

    def unfreeze(epoch):
        if epoch < len(stages):
            name = stages[epoch]
            for n, p in model.named_parameters():
                if n.startswith(name):
                    p.requires_grad = True
            return name
        return None

    return start, unfreeze
```

`start()` を最初に呼び、各エポック冒頭で `unfreeze(epoch)` を呼ぶ。**訓練可能パラメータ集合が変わるたびに optimizer を作り直す**——凍結パラメータが内部の momentum をまだ保持していると挙動が崩れる。

---

# Use It — 実運用の 3 行

ほとんどの実タスクには、`torchvision.models` + 3 行で十分：

```python
from torchvision.models import resnet50, ResNet50_Weights

model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
model.fc = nn.Linear(model.fc.in_features, num_classes)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
```

## より広いバックボーン動物園

- **`timm`** — 約 800 個の pretrained vision backbone を一貫 API で。`timm.create_model("resnet50", pretrained=True, num_classes=10)`。torchvision の zoo を超える fine-tune ならこれが標準。
- **`transformers`** — `AutoModelForImageClassification.from_pretrained(name, num_labels=N)` で ViT・BEiT・DeiT を text モデルと同じローディング規約で。

---

# AIとのつながり

| 概念 | どこで使われるか |
|---|---|
| 特徴抽出 | プロトタイピング、限られたデータでのベースライン |
| Discriminative LR | 検出・セグメンテーション・LLM ファインチューニング全般 |
| 段階的解凍 | ULMFiT、医療画像、限られた計算リソース |
| Layer-wise LR Decay | BEiT・DINOv2・ViT ファインチューニング標準 |
| BatchNorm 凍結 | 小データセット、ドメインギャップが大きいケース |
| Linear Probe | Self-Supervised 学習の評価（SimCLR・DINO・MAE） |
| Catastrophic Forgetting | LoRA・PEFT で対処、LLM ファインチューンの中心問題 |

---

# 演習

1. **(易)** ResNet18 を**線形プローブ**（バックボーン凍結）と**全層ファインチューン**で同じ合成 CIFAR データセットに適用。両精度を並べて表示。差が「特徴がよく転移している」シグナルか、その逆かを説明。
2. **(中)** バックボーンステージに **lr=1e-1** という大きすぎる値を**故意に**設定。訓練損失が爆発するのを確認 → `discriminative_param_groups` で回復させる。各ステージが発散し始める lr を記録。
3. **(難)** 医療画像データセット（CheXpert-small、PatchCamelyon、HAM10000）で **3 通り**を比較：(a) ImageNet 事前学習 + 凍結バックボーン + 線形ヘッド、(b) ImageNet 事前学習 + 全層 fine-tune、(c) スクラッチ訓練。精度と計算コストを報告。**スクラッチが追いつくデータサイズはどこ**か？

---

# 用語集

| 用語 | よく言われる説明 | 本当の意味 |
|---|---|---|
| 特徴抽出 | 「凍結してヘッド訓練」 | バックボーン全凍結、新規ヘッドだけ勾配を受ける |
| ファインチューニング | 「全層再訓練」 | 全パラメータ訓練可能、スクラッチより**ずっと小さい lr** |
| Discriminative LR | 「早期層は小さく」 | optimizer パラメータグループで早期 lr を後期の数分の 1 に |
| Layer-wise LR Decay | 「滑らかな lr 勾配」 | 層ごとに $\text{decay}^{L-k}$ 倍。Transformer fine-tune で一般的 |
| 破滅的忘却 | 「ImageNet を忘れた」 | 過大な lr が、新タスク信号が学ばれる前に事前学習特徴を上書き |
| BN 統計ドリフト | 「running mean が間違い」 | 異なる分布で計算された BN の running mean/var が、静かに精度を下げる |
| Linear Probe | 「凍結 + 線形ヘッド」 | 事前学習特徴の評価——凍結表現に対する最良線形分類器の精度 |

---

# さらに学ぶ

- Yosinski et al. (2014): [How transferable are features in deep neural networks?](https://arxiv.org/abs/1411.1792) — 層別転移性を定量化した論文
- Howard & Ruder (2018): [Universal Language Model Fine-tuning (ULMFiT)](https://arxiv.org/abs/1801.06146) — discriminative LR と段階的解凍の原典。アイデアは vision にも直接転移
- [timm 公式ドキュメント](https://huggingface.co/docs/timm) — 現代 vision backbone と fine-tune デフォルトの参考
- Kornblith et al. (2019): [Simple Framework for Linear-Probe Evaluation](https://arxiv.org/abs/1805.08974) — Linear-Probe 精度の意味と正しい報告法
