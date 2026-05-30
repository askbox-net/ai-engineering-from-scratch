---
title: "CNN — LeNet から ResNet へ"
subtitle: "過去 30 年の主要 CNN はすべて『Conv → 非線形 → ダウンサンプル』の同じレシピに 1 つだけ新しいアイデアを足したもの。歴史順に学ぶ"
author: "AI Engineering from Scratch — Phase 4 / Lesson 03"
lang: ja
---

# はじめに — 4 つのアイデアが視覚を変えた

2011 年、最良の ImageNet 分類器は top-5 精度 74%。**2012 年に AlexNet が 85%**。**2015 年に ResNet が 96%**。
新しいデータは無く、新世代 GPU も無い。改善はすべて**アーキテクチャのアイデア**から来ました。

2026 年に出荷するあらゆる本番バックボーンは、これらのアイデアの再結合です——だから「どのアイデアがどの論文から来たか」を知る必要があります。さらにアイデアは**他分野に転移し続けます**：grouped Conv は CNN から Transformer へ、残差接続は ResNet から世界中の LLM へ、BatchNorm は拡散モデルに生きている。

歴史を順に学ぶもう 1 つの利点：**MNIST に ResNet を使わない判断力**。各ファミリーのスケーリング曲線を知れば、どの位置に座ればよいか分かる。

ゴールは次の4つです。

- LeNet-5 → AlexNet → VGG → Inception → ResNet のアーキテクチャ系譜を追い、各ファミリーが寄与した新アイデアを 1 つずつ言える
- LeNet-5、VGG ブロック、ResNet BasicBlock を **40 行以下**で PyTorch 実装する
- なぜ残差接続が 1,000 層ネットを「訓練不可能」から「最先端」に変えたかを説明する
- 現代バックボーン（ResNet-18/50）を読み、ソースを見る前に**出力形状・受容野・パラメータ数**を予測する

---

# 1. 4 つのアイデア、4 つのファミリー

| 年 | モデル | 新アイデア |
|---|---|---|
| 1998 | **LeNet-5** | Conv + Pool + FC を数字認識に応用、CPU で訓練、6 万パラメータ |
| 2012 | **AlexNet** | 深さ + ReLU + Dropout + GPU 並列、ImageNet を 10 ポイント差で制覇 |
| 2014 | **VGG / Inception** | 3×3 だけ積む（VGG）、並列カーネルサイズ（Inception） |
| 2015 | **ResNet** | 恒等スキップ接続で 100+ 層の訓練を解禁 |

古典 vision でこの 4 跳躍以外に重要なことはほぼありません。

---

# 2. LeNet-5（1998）— あらゆる CNN の祖型

Yann LeCun の数字認識器。6 万パラメータ。2 つの Conv-Pool ブロック、2 つの全結合層、tanh 活性化。**現代の CNN がすべて継承するテンプレート**を定義しました：

```
input (1, 32, 32)
  conv 5×5 → (6, 28, 28)
  avg pool 2×2 → (6, 14, 14)
  conv 5×5 → (16, 10, 10)
  avg pool 2×2 → (16, 5, 5)
  flatten → 400
  dense → 120
  dense → 84
  dense → 10
```

**現代世界が CNN と呼ぶもの**——Conv とダウンサンプルの交互、その後の小さな分類ヘッド——はすべて LeNet を深く・広く・活性化を強化したもの。

---

# 3. AlexNet（2012）— ImageNet を破った 3 つの変更

1. **ReLU**（tanh の代わり）：勾配消失停止、訓練速度 6 倍
2. **Dropout**（全結合ヘッドに）：正則化が層として組み込まれる
3. **深さと幅**：5 Conv + 3 全結合、6,000 万パラメータ、GPU 2 枚で分割訓練

GPU 分割は当時のハードウェア制約への回避策で、アーキテクチャの本質ではありません——しかし**残る 3 つのアイデアは、今あなたが使うどのモデルにも入っています**。

---

# 4. VGG（2014）— 3×3 を積みまくる

「3×3 畳み込みだけを使い、深くしたら何が起きるか？」

```
ブロック: conv 3×3 → conv 3×3 → pool 2×2
繰り返し: 16 層 / 19 層
```

2 つの 3×3 Conv は 1 つの 5×5 Conv と**同じ 5×5 領域**を見るが、パラメータは少なく（$2 \times 9 C^2 = 18 C^2$ vs $25 C^2$）、間に追加の ReLU が入る。VGG はこの観察を**全アーキテクチャに**広げました。1 種類のブロックを繰り返すだけ——その単純さが「以降すべての基準点」になった。

代償：1.38 億パラメータ、訓練と推論のコスト大。

---

# 5. Inception（2014, 同年）— 全カーネルサイズを並列実行

Google の答え：「どのカーネルサイズを使うべきか？」 → **全部、並列で**。

入力フィーチャーマップ→（1×1 Conv / 3×3 Conv / 5×5 Conv / 3×3 max pool）→ チャンネル軸で concat。各枝が役割を分担：

- **1×1**：チャンネル混合
- **3×3**：局所テクスチャ
- **5×5**：大きなパターン
- **Pooling**：シフト不変な特徴

Inception v1 は各枝内に 1×1 Conv を**ボトルネック**として置き、パラメータ数を抑えました。

---

# 6. 劣化問題（Degradation Problem）

2015 年時点：VGG-19 は動く、VGG-32 は動かない。深さは助けるはずなのに、**約 20 層を超えると訓練損失もテスト損失も悪化**。これは過学習ではない——**オプティマイザが有用な重みを見つけられない**。理由：勾配が層ごとに乗算的に縮む。

$$
\frac{\partial \mathcal{L}}{\partial W_1}
= \frac{\partial \mathcal{L}}{\partial y} \cdot \frac{\partial f_L}{\partial f_{L-1}} \cdot \cdots \cdot \frac{\partial f_2}{\partial f_1} \cdot \frac{\partial f_1}{\partial W_1}
$$

各係数の絶対値が 1 未満なら、100 個積むと**ゼロ**。BatchNorm が 19 層までは救うが、30 層を超えるとそれでも不足。

---

# 7. ResNet（2015）— 1 つの変更がすべてを解決

He, Zhang, Ren, Sun が提案したたった 1 行：

$$
\text{標準ブロック}: \quad y = F(x)
$$
$$
\text{残差ブロック}: \quad y = F(x) + x
$$

`+x` の意味：**層は $F(x) = 0$ にすれば「何もしない」を選べる**。1,000 層 ResNet は最悪でも 1 層と同等の性能になる——どのブロックにも「逃げ道」があるから。
この保証で、オプティマイザは各ブロックを**わずかに有用**にする気になり、わずかに有用 × 100 が最先端を生んだ。

```{=latex}
\begin{center}
\begin{tikzpicture}[scale=0.85, font=\scriptsize,
  layer/.style={draw, rounded corners=2pt, minimum height=7mm, minimum width=18mm, font=\scriptsize},
  conv/.style={layer, fill=blue!15},
  bn/.style={layer, fill=green!15},
  relu/.style={layer, fill=orange!15},
  add/.style={draw, circle, fill=yellow!30, minimum size=7mm, inner sep=0pt, font=\scriptsize\bfseries}
]
  % ===== Plain Block =====
  \node[font=\bfseries] at (0, 7.3) {Plain Block};
  \node[font=\tiny, gray] at (0, 6.8) {(VGG 風)};

  \node[conv]  (p_c1) at (0, 6.0) {Conv 3×3};
  \node[bn]    (p_b1) at (0, 5.1) {BN};
  \node[relu]  (p_r1) at (0, 4.2) {ReLU};
  \node[conv]  (p_c2) at (0, 3.3) {Conv 3×3};
  \node[bn]    (p_b2) at (0, 2.4) {BN};
  \node[relu]  (p_r2) at (0, 1.5) {ReLU};

  \node at (0, 6.8) {};
  \node[font=\tiny] at (0, 6.9) {$x$};

  \draw[->] (p_c1) -- (p_b1);
  \draw[->] (p_b1) -- (p_r1);
  \draw[->] (p_r1) -- (p_c2);
  \draw[->] (p_c2) -- (p_b2);
  \draw[->] (p_b2) -- (p_r2);
  \draw[->] (p_r2) -- (0, 0.6) node[below, font=\tiny]{$y = F(x)$};
  \draw[->] (0, 6.9) -- (p_c1);

  \node[font=\tiny, gray, align=center] at (0, -0.3)
    {勾配は層ごとに\\乗算的に縮む};

  % ===== Residual Block =====
  \node[font=\bfseries] at (5.5, 7.3) {Residual Block};
  \node[font=\tiny, gray] at (5.5, 6.8) {(ResNet)};

  \node[conv]  (r_c1) at (5.5, 6.0) {Conv 3×3};
  \node[bn]    (r_b1) at (5.5, 5.1) {BN};
  \node[relu]  (r_r1) at (5.5, 4.2) {ReLU};
  \node[conv]  (r_c2) at (5.5, 3.3) {Conv 3×3};
  \node[bn]    (r_b2) at (5.5, 2.4) {BN};
  \node[add]   (r_add) at (5.5, 1.5) {$+$};
  \node[relu]  (r_r2) at (5.5, 0.6) {ReLU};

  \node[font=\tiny] at (5.5, 6.9) {$x$};

  \draw[->] (5.5, 6.9) -- (r_c1);
  \draw[->] (r_c1) -- (r_b1);
  \draw[->] (r_b1) -- (r_r1);
  \draw[->] (r_r1) -- (r_c2);
  \draw[->] (r_c2) -- (r_b2);
  \draw[->] (r_b2) -- (r_add);
  \draw[->] (r_add) -- (r_r2);
  \draw[->] (r_r2) -- (5.5, -0.3) node[below, font=\tiny]{$y = F(x) + x$};

  % skip connection（右側を回る赤い線）
  \draw[->, red!70, very thick] (5.5, 6.7) -- (7.3, 6.7) -- (7.3, 1.5) -- (r_add.east);
  \node[red!70, font=\tiny, align=center, anchor=west] at (7.4, 4.0)
    {恒等\\スキップ\\接続};

  \node[font=\tiny, gray, align=center] at (5.5, -1.3)
    {$F(x) \to 0$ なら $y = x$\\「何もしない」が常に選択肢};

  % 比較メモ
  \draw[gray!50] (3.0, 7.5) -- (3.0, -1.5);
  \node[font=\tiny, align=center, gray] at (3.0, -2.2)
    {左：勾配が消える $\Rightarrow$ 20 層が限界 \quad\quad
     右：勾配が直接流れる $\Rightarrow$ 1,000 層が訓練可能};
\end{tikzpicture}
\end{center}
```

**読み方**：

- **左（Plain）**：Conv → BN → ReLU を直列に積む。勾配が層ごとの微分の積で縮み、20 層が限界。
- **右（Residual）**：同じ計算 $F(x)$ に**入力 $x$ を恒等で加える**。赤い skip connection が**勾配の高速道路**になり、深いネットでも勾配が直接流れる。$F(x) = 0$ なら出力は入力そのまま——「何もしない」が常に選択肢で、深さによる劣化が起きない。

## ブロックの 2 バリアント

- **BasicBlock**（ResNet-18/34）：3×3 Conv 2 つ + 全体を skip
- **Bottleneck**（ResNet-50/101/152）：1×1 で次元削減 → 3×3 → 1×1 で次元復元 + 全体を skip。高チャンネル数で安価

スキップが**ストライド 2 のダウンサンプル**を跨ぐときは、恒等を `1×1 stride=2` Conv に置き換えて形状を合わせます。

## なぜ視覚以外でも残差が効くか

ResNet のアイデアは画像分類のためではありません。**深いネットを「祈り」から「信頼できるエンジニアリングツール」に変えた**——これが本質。
Phase 7 で見る Transformer の各ブロックには**完全に同じ skip 接続**があります。**ResNet なしには GPT も無い**。

---

# Build It — 実装で確認する

## LeNet-5（40 行未満）

```python
import torch, torch.nn as nn, torch.nn.functional as F

class LeNet5(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 6, kernel_size=5)
        self.conv2 = nn.Conv2d(6, 16, kernel_size=5)
        self.pool  = nn.AvgPool2d(2)
        self.fc1   = nn.Linear(16 * 5 * 5, 120)
        self.fc2   = nn.Linear(120, 84)
        self.fc3   = nn.Linear(84, num_classes)

    def forward(self, x):
        x = self.pool(torch.tanh(self.conv1(x)))
        x = self.pool(torch.tanh(self.conv2(x)))
        x = torch.flatten(x, 1)
        x = torch.tanh(self.fc1(x))
        x = torch.tanh(self.fc2(x))
        return self.fc3(x)

net = LeNet5()
x = torch.randn(1, 1, 32, 32)
print(f"output: {net(x).shape}")                              # [1, 10]
print(f"params: {sum(p.numel() for p in net.parameters()):,}") # 61,706
```

**61,706 パラメータ**——これが現代 vision を始めた数字分類器のすべて。

## VGG ブロック

```python
class VGGBlock(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        self.conv1 = nn.Conv2d(in_c, out_c, kernel_size=3, padding=1)
        self.bn1   = nn.BatchNorm2d(out_c)
        self.conv2 = nn.Conv2d(out_c, out_c, kernel_size=3, padding=1)
        self.bn2   = nn.BatchNorm2d(out_c)
        self.pool  = nn.MaxPool2d(2)

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        return self.pool(x)

class MiniVGG(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.stack = nn.Sequential(
            VGGBlock(3, 32), VGGBlock(32, 64), VGGBlock(64, 128),
        )
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Linear(128, num_classes),
        )
    def forward(self, x):
        return self.head(self.stack(x))
```

3 ブロック + Adaptive Pool + 線形 1 つ。約 29 万パラメータ。

## ResNet BasicBlock

```python
class BasicBlock(nn.Module):
    def __init__(self, in_c, out_c, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_c, out_c, 3, stride=stride, padding=1, bias=False)
        self.bn1   = nn.BatchNorm2d(out_c)
        self.conv2 = nn.Conv2d(out_c, out_c, 3, stride=1, padding=1, bias=False)
        self.bn2   = nn.BatchNorm2d(out_c)
        if stride != 1 or in_c != out_c:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_c, out_c, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_c),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = out + self.shortcut(x)                     # ← 残差加算
        return F.relu(out)
```

**`bias=False` の理由**：直後の BatchNorm の `beta` パラメータがバイアスを担うので、Conv にもバイアスを持たせると無駄。
**`shortcut` が Identity でない場合**：stride またはチャンネル数が変わるとき、`1×1 Conv` で形状を合わせる必要がある。

## TinyResNet — CIFAR サイズ向け

```python
class TinyResNet(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32), nn.ReLU(inplace=True),
        )
        self.layer1 = self._group(32,  32,  2, stride=1)
        self.layer2 = self._group(32,  64,  2, stride=2)
        self.layer3 = self._group(64,  128, 2, stride=2)
        self.layer4 = self._group(128, 256, 2, stride=2)
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Linear(256, num_classes),
        )

    def _group(self, in_c, out_c, n, stride):
        blocks = [BasicBlock(in_c, out_c, stride=stride)]
        for _ in range(n - 1):
            blocks.append(BasicBlock(out_c, out_c, stride=1))
        return nn.Sequential(*blocks)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x); x = self.layer2(x)
        x = self.layer3(x); x = self.layer4(x)
        return self.head(x)
```

4 グループ × 2 ブロック、グループ 2/3/4 の冒頭で stride 2 ダウンサンプル、チャンネル数を倍々に。約 280 万パラメータ。**ResNet-152 まで綺麗にスケールする標準レシピ**。

## 3 世代を比較

```python
def summary(name, net, x):
    y = net(x)
    params = sum(p.numel() for p in net.parameters())
    print(f"{name:12s}  {tuple(x.shape)} → {tuple(y.shape)}  params {params:>10,}")

summary("LeNet5",     LeNet5(),     torch.randn(1, 1, 32, 32))
summary("MiniVGG",    MiniVGG(),    torch.randn(1, 3, 32, 32))
summary("TinyResNet", TinyResNet(), torch.randn(1, 3, 32, 32))
```

**3 モデル・3 世代・3 桁差のパラメータ数**。CIFAR-10 で数エポック訓練すると：LeNet 60%、MiniVGG 89%、TinyResNet 93%。

---

# Use It — torchvision の事前学習モデル

```python
from torchvision.models import resnet18, ResNet18_Weights, vgg16, VGG16_Weights

r18 = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1).eval()
v16 = vgg16(weights=VGG16_Weights.IMAGENET1K_V1).eval()

print(f"ResNet-18 params: {sum(p.numel() for p in r18.parameters()):,}")  # 11.7M
print(f"VGG-16   params: {sum(p.numel() for p in v16.parameters()):,}")   # 138M
```

**ResNet-18 = 1,170 万パラメータ、VGG-16 = 1.38 億パラメータ**。ImageNet top-1 精度は似ている（69.8% vs 71.6%）。
**残差接続が 12 倍のパラメータ効率向上**を生み、これが ResNet 系が 2016 年〜2021 年に支配的だった理由。GPU メモリと推論レイテンシが制約となる実運用では今も主役。

## 転移学習：3 行

```python
for p in r18.parameters():
    p.requires_grad = False              # バックボーン凍結
r18.fc = nn.Linear(r18.fc.in_features, 10)  # ヘッド差し替え
```

10 クラス CIFAR 分類器を「ImageNet が払ったコストの上に」乗せ替え完了。

---

# AIとのつながり

| 概念 | どこで使われるか |
|---|---|
| Conv + Pool スタック | LeNet〜ConvNeXt のすべて |
| ReLU + Dropout | あらゆる現代 NN |
| 3×3 スタック（VGG） | ResNet・ConvNeXt の哲学的継承 |
| 並列カーネル（Inception） | Vision Transformer のヘッド設計に痕跡 |
| **残差接続** | ResNet・Transformer・Diffusion——**ほぼ全現代モデル** |
| Bottleneck | ResNet-50+・MobileNet・EfficientNet |
| BatchNorm | 訓練の安定化、深いネットの前提 |
| 転移学習 | あらゆる実運用 vision プロジェクトの第一手 |

---

# 演習

1. **(易)** `TinyResNet` のパラメータを層ごとに手計算し、`sum(p.numel() for p in net.parameters())` と一致するか確認。最多はどこ（Conv・BN・ヘッド）？
2. **(中)** **Bottleneck ブロック**（1×1 → 3×3 → 1×1 + skip）を実装し、CIFAR 用 ResNet-50 風ネットを構築。`TinyResNet` とパラメータ数を比較。
3. **(難)** `BasicBlock` の skip 接続を**削除**し、34 ブロックの「plain」ネットと 34 ブロック ResNet を CIFAR-10 で 10 エポックずつ訓練。訓練損失曲線をプロット——**He et al. Figure 1** の「深いプレーンネットは浅いツインより損失が高くなる」を再現せよ。

---

# 用語集

| 用語 | よく言われる説明 | 本当の意味 |
|---|---|---|
| バックボーン | 「モデル」 | タスクヘッドに渡す特徴マップを生成する Conv ブロックの積み |
| 残差接続 | 「スキップ接続」 | `y = F(x) + x`。$F = 0$ で恒等になる選択肢を提供し、任意の深さを訓練可能に |
| BasicBlock | 「3×3 Conv 2 つ + skip」 | ResNet-18/34 の構成要素：Conv-BN-ReLU-Conv-BN-add-ReLU |
| Bottleneck | 「1×1↓・3×3・1×1↑」 | ResNet-50/101/152 のブロック。高チャンネル数で安価 |
| 劣化問題 | 「深いほど悪化」 | 約 20 層を超えると訓練・テスト誤差ともに増加。残差接続で解決 |
| ステム | 「最初の層」 | 3 チャンネル入力をベース特徴幅に変換する初期 Conv。ImageNet で 7×7 stride 2、CIFAR で 3×3 stride 1 |
| ヘッド | 「分類器」 | 最後のバックボーンブロック以降の層：Adaptive Pool・Flatten・Linear |
| 転移学習 | 「事前学習重みを使う」 | ImageNet で訓練した backbone をロードし、自タスクではヘッドのみ微調整 |

---

# さらに学ぶ

- He et al. (2015): [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385) — ResNet の原論文。全 Figure 必読
- Simonyan & Zisserman (2014): [Very Deep Convolutional Networks](https://arxiv.org/abs/1409.1556) — VGG 原論文。「なぜ 3×3」の最良の参考
- Krizhevsky et al. (2012): [ImageNet Classification with Deep CNNs](https://papers.nips.cc/paper_files/paper/2012/hash/c399862d3b9d6b76c8436e924a68c45b-Abstract.html) — AlexNet。手設計特徴量の時代を終わらせた論文
- Szegedy et al. (2014): [Going Deeper with Convolutions](https://arxiv.org/abs/1409.4842) — Inception v1。並列フィルタのアイデア
