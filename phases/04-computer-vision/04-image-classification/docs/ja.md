---
title: "画像分類"
subtitle: "分類器とは、ピクセルからクラス確率分布への関数。残りはすべて配管"
author: "AI Engineering from Scratch — Phase 4 / Lesson 04"
lang: ja
---

# はじめに — 「バグの 80% はモデルではなくパイプライン」

出荷されるあらゆる vision タスクは、どこかのレベルで**画像分類**に帰着します。検出は領域を分類、セグメンテーションはピクセルを分類、検索はクラス重心との類似度でランキング。
**分類を正しく組む技能**——データセットループ・拡張ポリシー・損失・評価——は Phase 4 の他の全タスクへ転移します。

**分類のバグはモデルではなく、パイプラインに住んでいます**：壊れた正規化、シャッフルしていない訓練セット、ラベルを歪める拡張、訓練データに汚染された検証分割、エポック 30 で静かに発散する学習率。**正しく組めば 93% 出る CNN**が、壊れたまま **70〜75%** で止まる——そして損失曲線は最後まで**もっともらしく**見える。

このレッスンでは**全パイプラインを手で配線**し、各部品を検査可能にします。バグを隠す可能性のある `torchvision.datasets` のラッパーは使いません。

ゴールは次の4つです。

- CIFAR-10 のエンドツーエンド分類パイプライン（Dataset・拡張・モデル・訓練ループ・評価）を構築
- 各部品（DataLoader・損失・Optimizer・スケジューラ・拡張）の役割と、壊れたときの損失曲線パターンを予測できる
- **Mixup・Cutout・ラベルスムージング**をゼロから実装し、いつ追加する価値があるか説明
- **混同行列**とクラスごとの precision/recall を読み、集計精度を超えてデータセット・モデル失敗を診断する

---

# 1. 分類パイプラインの 5 不変量

訓練ループを書くたびに**チェックする 5 つの不変量**：

1. `model.train()` を訓練前、`model.eval()` を評価前——Dropout と BN の挙動が切り替わる
2. `.zero_grad()` を `.backward()` の前——勾配累積防止
3. メトリック蓄積で `.item()`——計算グラフを保持しない
4. 評価中は `@torch.no_grad()`——メモリと時間の節約、副作用防止
5. **生 logits** に argmax——softmax は不要、同じ結果

---

# 2. 交差エントロピー・logits・softmax

分類器は画像ごとに $C$ 個の **logits** を生成。Softmax で確率分布に変換：

$$
\text{softmax}(z)_i = \frac{\exp(z_i)}{\sum_j \exp(z_j)}
$$

**交差エントロピー**は正解クラスの負の対数確率：

$$
\text{CE}(z, y) = -\log\!\left(\text{softmax}(z)_y\right) = -z_y + \log\!\sum_j \exp(z_j)
$$

右辺が**数値的に安定な形**（log-sum-exp）。`nn.CrossEntropyLoss` は softmax + NLL を 1 演算に融合し、**生 logits を直接受け取ります**。
**自分で softmax を先にかけるとほぼ確実にバグ**——$\log(\text{softmax}(\text{softmax}(z)))$ という意味のない量を計算してしまう。

---

# 3. なぜデータ拡張が効くか

CNN は重み共有から**平行移動に対する誘導バイアス**は持つが、クロップ・反転・色ジッタ・遮蔽への不変性は組み込まれていない。**唯一の教え方は、それを練習させるピクセルを見せること**。

```
オリジナル:     「左向きの犬」
水平反転:       「右向きの犬」          ← 同じラベル、別ピクセル
回転 +15 度:    「少し傾いた犬」
色ジッタ:       「暖色光下の犬」
Random Erasing: 「一部隠された犬」
```

**ルール**：拡張はラベルを保たねばならない。Cutout と回転は「6」を「9」に変える——数字データセットでは回転範囲を小さく、そのドメインの不変性を尊重する拡張を選ぶ。

## Mixup と Cutmix

**通常の拡張**はピクセルだけ変換し、ラベルは one-hot のまま。**Mixup と Cutmix は両方を補間**します：

$$
\text{Mixup}: \quad x = \lambda x_i + (1-\lambda) x_j, \qquad y = \lambda y_i + (1-\lambda) y_j, \qquad \lambda \sim \text{Beta}(\alpha, \alpha)
$$

$$
\text{Cutmix}: \quad x_j \text{ の矩形を } x_i \text{ に貼り付け}, \qquad y = \text{面積比で混合}
$$

**訓練損失は上がるがテスト精度は上がる**——あらゆる分類器に最も安価な頑健性アップグレード。

## ラベルスムージング

`[0, 0, 1, 0, 0]` で訓練する代わりに、$\varepsilon = 0.1$ で `[ε/C, ε/C, 1-ε, ε/C, ε/C]` で訓練。**モデルが過度に鋭い logits を出すのを防ぎ**、ほぼ無料でキャリブレーション改善。PyTorch 1.10 以降は `nn.CrossEntropyLoss(label_smoothing=0.1)` で組み込み。

---

# 4. 集計精度を超える評価

集計精度は不均衡を隠す。**90:10 二値分類器が常に多数派を予測**すれば精度 90%。実際に何が起きているかを示すツール：

- **クラスごとの精度**：性能の低いクラスを即座に可視化
- **混同行列**：$C \times C$ グリッド、行 $i$ 列 $j$ = 真クラス $i$ をクラス $j$ と予測した数。**対角が正解、オフ対角があなたの問題**
- **Top-1 / Top-5**：上位 1 / 5 予測に正解が含まれるか。ImageNet で「Norwich terrier」vs「Norfolk terrier」のような曖昧クラスに重要
- **キャリブレーション（ECE）**：「確信度 0.8 の予測」は本当に 80% 当たるか？ 現代ネットは**系統的に過信**——温度スケーリングかラベルスムージングで修正

## 混同行列を視覚化する

10 クラスの分類結果を、対角が濃い・特定の混同が際立つヒートマップで見ます：

```{=latex}
\begin{center}
\begin{tikzpicture}[scale=0.55, font=\tiny]
  % 軸ラベル
  \node[font=\scriptsize\bfseries] at (5, 11.3) {混同行列（10 クラス分類、行 = 真、列 = 予測）};

  % クラスラベル（上）
  \foreach \c/\name in {0/0,1/1,2/2,3/3,4/4,5/5,6/6,7/7,8/8,9/9} {
    \pgfmathsetmacro{\x}{\c + 0.5}
    \node[font=\tiny] at (\x, 10.4) {\name};
  }
  \node[font=\tiny] at (5, 10.85) {予測クラス →};

  % クラスラベル（左）
  \foreach \r/\name in {0/0,1/1,2/2,3/3,4/4,5/5,6/6,7/7,8/8,9/9} {
    \pgfmathsetmacro{\y}{9.5 - \r}
    \node[font=\tiny, anchor=east] at (-0.2, \y+0.5) {\name};
  }
  \node[font=\tiny, rotate=90] at (-0.9, 5) {真クラス →};

  % 混同行列のセル：対角は濃い緑（正解）、特定オフ対角（3-5 と 5-3）は赤強調、その他は薄
  \foreach \r in {0,1,2,3,4,5,6,7,8,9} {
    \foreach \c in {0,1,2,3,4,5,6,7,8,9} {
      \pgfmathsetmacro{\y}{9 - \r}

      % 値の決定
      \pgfmathtruncatemacro{\diag}{ifthenelse(\r == \c, 1, 0)}
      \pgfmathtruncatemacro{\confa}{ifthenelse(\r == 3 && \c == 5, 1, 0)}
      \pgfmathtruncatemacro{\confb}{ifthenelse(\r == 5 && \c == 3, 1, 0)}

      \ifnum\diag=1
        \fill[green!50!black, opacity=0.7] (\c, \y) rectangle (\c+1, \y+1);
        \node[white, font=\tiny\bfseries] at (\c+0.5, \y+0.5) {92};
      \else
        \ifnum\confa=1
          \fill[red!70, opacity=0.7] (\c, \y) rectangle (\c+1, \y+1);
          \node[white, font=\tiny\bfseries] at (\c+0.5, \y+0.5) {18};
        \else
          \ifnum\confb=1
            \fill[red!70, opacity=0.7] (\c, \y) rectangle (\c+1, \y+1);
            \node[white, font=\tiny\bfseries] at (\c+0.5, \y+0.5) {15};
          \else
            \fill[gray!15] (\c, \y) rectangle (\c+1, \y+1);
            \node[gray!60, font=\tiny] at (\c+0.5, \y+0.5) {1};
          \fi
        \fi
      \fi
      \draw[gray!40] (\c, \y) rectangle (\c+1, \y+1);
    }
  }

  % 凡例
  \fill[green!50!black, opacity=0.7] (0, -1) rectangle (0.6, -0.5);
  \node[font=\tiny, anchor=west] at (0.7, -0.75) {対角（正解）};
  \fill[red!70, opacity=0.7] (3, -1) rectangle (3.6, -0.5);
  \node[font=\tiny, anchor=west] at (3.7, -0.75) {問題のオフ対角（混同）};
  \fill[gray!15] (7, -1) rectangle (7.6, -0.5);
  \node[font=\tiny, anchor=west] at (7.7, -0.75) {ほぼゼロ};

  % 結論
  \node[font=\tiny, gray, align=center] at (5, -2.0)
    {クラス 3 を 5 と予測 = 18 件、クラス 5 を 3 と予測 = 15 件\\
     $\Rightarrow$ クラス 3-5 間に特化した混同。データ追加や拡張で対処};
\end{tikzpicture}
\end{center}
```

**読み方**：

- **対角（緑、92）**：各クラスで 92 件正解
- **オフ対角の赤（18, 15）**：クラス 3 ↔ 5 の**特化した混同**——アクション可能な情報
- **その他のオフ対角（薄灰、1）**：ほぼゼロ、問題なし

集計精度だけ見ると「全クラス 92%」で同じに見えますが、混同行列は**どのクラスペアに介入すべきか**を直接教えてくれる。

---

# Build It — エンドツーエンドの分類パイプライン

## 合成データセット（再現性のため）

```python
import numpy as np
import torch
from torch.utils.data import Dataset

def synthetic_cifar(num_per_class=1000, num_classes=10, seed=0):
    rng = np.random.default_rng(seed)
    X, Y = [], []
    for c in range(num_classes):
        centre = rng.uniform(0, 1, (3,))
        freq = 2 + c
        for _ in range(num_per_class):
            yy, xx = np.meshgrid(np.linspace(0, 1, 32), np.linspace(0, 1, 32), indexing="ij")
            r = np.sin(xx * freq) * 0.5 + centre[0]
            g = np.cos(yy * freq) * 0.5 + centre[1]
            b = (xx + yy) * 0.5 * centre[2]
            img = np.stack([r, g, b], axis=-1) + rng.normal(0, 0.08, (32, 32, 3))
            X.append(np.clip(img, 0, 1).astype(np.float32))
            Y.append(c)
    X, Y = np.stack(X), np.array(Y)
    idx = rng.permutation(len(X))
    return X[idx], Y[idx]

class ArrayDataset(Dataset):
    def __init__(self, X, Y, transform=None):
        self.X, self.Y, self.transform = X, Y, transform
    def __len__(self):
        return len(self.X)
    def __getitem__(self, i):
        img = self.X[i]
        if self.transform is not None:
            img = self.transform(img)
        return torch.from_numpy(img).permute(2, 0, 1), int(self.Y[i])
```

## 正規化と拡張

```python
def standardize(mean, std):
    mean = np.array(mean, dtype=np.float32)
    std  = np.array(std,  dtype=np.float32)
    def fn(img): return (img - mean) / std
    return fn

def random_hflip(p=0.5):
    def fn(img):
        if np.random.random() < p:
            return img[:, ::-1, :].copy()
        return img
    return fn

def random_crop(pad=4):
    def fn(img):
        h, w = img.shape[:2]
        padded = np.pad(img, ((pad, pad), (pad, pad), (0, 0)), mode="reflect")
        y, x = np.random.randint(0, 2*pad), np.random.randint(0, 2*pad)
        return padded[y:y+h, x:x+w, :]
    return fn

def compose(*fns):
    def fn(img):
        for f in fns: img = f(img)
        return img
    return fn
```

**Reflect-pad** で crop の前にパディング——zero-pad は黒帯シグナルをモデルが学んでしまう。

## Mixup

```python
def mixup_batch(x, y, num_classes, alpha=0.2):
    if alpha <= 0:
        return x, torch.nn.functional.one_hot(y, num_classes).float()
    lam = float(np.random.beta(alpha, alpha))
    idx = torch.randperm(x.size(0), device=x.device)
    x_mixed = lam * x + (1 - lam) * x[idx]
    y_onehot = torch.nn.functional.one_hot(y, num_classes).float()
    y_mixed = lam * y_onehot + (1 - lam) * y_onehot[idx]
    return x_mixed, y_mixed

def soft_cross_entropy(logits, soft_targets):
    return -(soft_targets * torch.log_softmax(logits, dim=-1)).sum(-1).mean()
```

`soft_cross_entropy` は soft ラベルに対する交差エントロピー。one-hot で渡せば通常版と等価。

## 訓練ループ（5 不変量を反映）

```python
import torch.nn as nn
from torch.optim import SGD
from torch.optim.lr_scheduler import CosineAnnealingLR

def train_one_epoch(model, loader, optimizer, device, num_classes, use_mixup=True):
    model.train()                                        # ① train モード
    total, correct, loss_sum = 0, 0, 0.0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        if use_mixup:
            x_m, y_soft = mixup_batch(x, y, num_classes)
            logits = model(x_m)
            loss = soft_cross_entropy(logits, y_soft)
        else:
            logits = model(x)
            loss = nn.functional.cross_entropy(logits, y, label_smoothing=0.1)
        optimizer.zero_grad()                            # ② 勾配リセット
        loss.backward()
        optimizer.step()
        loss_sum += loss.item() * x.size(0)              # ③ .item() で蓄積
        total += x.size(0)
        with torch.no_grad():
            correct += (logits.argmax(-1) == y).sum().item()  # ⑤ 生 logits に argmax
    return loss_sum / total, correct / total

@torch.no_grad()                                          # ④ 評価は no_grad
def evaluate(model, loader, device, num_classes):
    model.eval()                                          # ① eval モード
    total, correct, loss_sum = 0, 0, 0.0
    cm = torch.zeros(num_classes, num_classes, dtype=torch.long)
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss = nn.functional.cross_entropy(logits, y)
        pred = logits.argmax(-1)
        for t, p in zip(y.cpu(), pred.cpu()):
            cm[t, p] += 1
        loss_sum += loss.item() * x.size(0)
        total += x.size(0)
        correct += (pred == y).sum().item()
    return loss_sum / total, correct / total, cm
```

## 配線して実行

```python
from torch.utils.data import DataLoader

X, Y = synthetic_cifar(num_per_class=500)
split = int(0.9 * len(X))
X_train, Y_train, X_val, Y_val = X[:split], Y[:split], X[split:], Y[split:]

mean, std = [0.5, 0.5, 0.5], [0.25, 0.25, 0.25]
train_tf = compose(random_hflip(), random_crop(pad=4), standardize(mean, std))
eval_tf  = standardize(mean, std)

train_ds = ArrayDataset(X_train, Y_train, transform=train_tf)
val_ds   = ArrayDataset(X_val,   Y_val,   transform=eval_tf)
train_loader = DataLoader(train_ds, batch_size=128, shuffle=True)
val_loader   = DataLoader(val_ds,   batch_size=256, shuffle=False)

device = "cuda" if torch.cuda.is_available() else "cpu"
model = TinyResNet(num_classes=10).to(device)            # 前レッスンの ResNet
optimizer = SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4, nesterov=True)
scheduler = CosineAnnealingLR(optimizer, T_max=10)

for epoch in range(10):
    tr_loss, tr_acc = train_one_epoch(model, train_loader, optimizer, device, 10)
    va_loss, va_acc, _ = evaluate(model, val_loader, device, 10)
    scheduler.step()
    print(f"epoch {epoch:2d}  lr {scheduler.get_last_lr()[0]:.4f}  "
          f"train {tr_loss:.3f}/{tr_acc:.3f}  val {va_loss:.3f}/{va_acc:.3f}")
```

合成データで 5 エポック以内にほぼ完全な検証精度——**パイプラインが正しい証明**。データセットを実 CIFAR-10 に差し替えれば、**同じループで ~90% に到達**。

## 混同行列を読む

```python
def print_confusion(cm, labels=None):
    c = cm.shape[0]
    labels = labels or [str(i) for i in range(c)]
    print(f"{'':>6}" + "".join(f"{l:>5}" for l in labels))
    for i in range(c):
        print(f"{labels[i]:>6}" + "".join(f"{v:>5}" for v in cm[i].tolist()))
    tp = cm.diag().float()
    fp = cm.sum(0).float() - tp
    fn = cm.sum(1).float() - tp
    prec = tp / (tp + fp).clamp_min(1)
    rec  = tp / (tp + fn).clamp_min(1)
    f1   = 2 * prec * rec / (prec + rec).clamp_min(1e-9)
    for i in range(c):
        print(f"{labels[i]:>6}  prec {prec[i]:.3f}  rec {rec[i]:.3f}  f1 {f1[i]:.3f}")
```

行は真クラス、列は予測。**特定のオフ対角に偏った数**があれば、そこに介入すべき——データ追加かクラス特化の拡張。

---

# Use It — torchvision でフル CIFAR-10

```python
from torchvision.datasets import CIFAR10
from torchvision.transforms import Compose, RandomCrop, RandomHorizontalFlip, ToTensor, Normalize

mean = (0.4914, 0.4822, 0.4465)                          # CIFAR-10 固有
std  = (0.2470, 0.2435, 0.2616)

train_tf = Compose([
    RandomCrop(32, padding=4, padding_mode="reflect"),
    RandomHorizontalFlip(),
    ToTensor(),
    Normalize(mean, std),
])
eval_tf = Compose([ToTensor(), Normalize(mean, std)])

train_ds = CIFAR10(root="./data", train=True,  download=True, transform=train_tf)
val_ds   = CIFAR10(root="./data", train=False, download=True, transform=eval_tf)
```

**2 つの注意点**：

1. mean/std は**データセット固有**——CIFAR-10 訓練集合で計算した値で、ImageNet 統計ではない。コピペすると約 1% の精度漏れが発生（誰もプロファイルしないと気付かない）
2. **Reflect pad** がコミュニティのデフォルトクロップポリシー

---

# AIとのつながり

| 概念 | どこで使われるか |
|---|---|
| 5 不変量訓練ループ | あらゆる PyTorch プロジェクト |
| 拡張ポリシー | 検出・セグメンテーション・self-supervised すべて |
| Mixup / Cutmix | ImageNet SOTA レシピの標準 |
| ラベルスムージング | Transformer 訓練、CV モデルの定番 |
| 混同行列 | 不均衡データ・医療画像・実運用のエラー診断 |
| Top-k 精度 | ImageNet 評価、検索タスク |
| キャリブレーション（ECE） | 医療診断・自動運転——「確信度」が意味を持つ場面 |

---

# 演習

1. **(易)** Mixup あり / なしで合成データセットを 5 エポック訓練。訓練 / 検証損失をプロットし、**Mixup 訓練損失が高いのに検証精度は同等以上**である理由を説明。
2. **(中)** **Cutout**（訓練画像にランダムな 8×8 ゼロ矩形）を実装し、（拡張なし／hflip+crop／+ cutout／+ mixup）の 4 通りで検証精度を比較。
3. **(難)** CIFAR-100（100 クラス、同入力サイズ）パイプラインを構築し、ResNet-34 で**公表値の 1% 以内**を再現。3 つの学習率と 2 つの weight decay をスイープ、CSV にログ、最終的に**最多混同ペア**の表を出力。

---

# 用語集

| 用語 | よく言われる説明 | 本当の意味 |
|---|---|---|
| logits | 「生出力」 | softmax 前の $C$ 次元ベクトル。`CrossEntropyLoss` はこれを直接受け取る |
| 交差エントロピー | 「損失」 | 正解クラスの負の対数確率。log-softmax + NLL を 1 演算で安定計算 |
| DataLoader | 「バッチを返すやつ」 | データセットをシャッフル・バッチ・並列ロード。**訓練バグの半分の原因** |
| データ拡張 | 「ランダム変換」 | ラベルを保つピクセル変換。CNN が持たない不変性を教える |
| Mixup / Cutmix | 「2 画像を混ぜる」 | 入力とラベル両方を補間。滑らかな補間を学ばせる |
| ラベルスムージング | 「ターゲットを柔らかく」 | one-hot を $(1-\varepsilon, \varepsilon/(C-1), \ldots)$ に。キャリブレーション改善 |
| Top-k 精度 | 「Top-5」 | 正解が上位 k 予測に含まれるか。曖昧クラスが多いデータセット用 |
| 混同行列 | 「エラーの居場所」 | $C \times C$ 表。$(i, j)$ = 真 $i$ を $j$ と予測した数 |

---

# さらに学ぶ

- [CS231n: Training Neural Networks](https://cs231n.github.io/neural-networks-3/) — 訓練パイプラインの単一ページガイド
- He et al. (2019): [Bag of Tricks for Image Classification](https://arxiv.org/abs/1812.01187) — ImageNet で ResNet 精度を 3〜4% 押し上げるすべての小技
- Zhang et al. (2017): [mixup: Beyond Empirical Risk Minimization](https://arxiv.org/abs/1710.09412) — mixup 原論文
- Guo et al. (2017): [On Calibration of Modern Neural Networks](https://arxiv.org/abs/1706.04599) — 現代ネットの過信を実証、温度スケーリングで修正
