---
title: "自作ミニフレームワーク — Module・Sequential・Optimizer をゼロから"
subtitle: "ニューロン・層・逆伝播・活性化・損失・最適化・正則化・初期化・LR スケジュールを 9 レッスンで作ってきた。今度はそれらを「フレームワーク」として配線する——PyTorch ではなく、自分の手で"
author: "AI Engineering from Scratch — Phase 3 / Lesson 10"
lang: ja
---

# はじめに — フレームワークとは何か

これまでの 9 レッスンで、深層学習の構成部品をすべて作りました——`Value` クラス、勾配計算、ReLU、シグモイド、BCE、Adam、Dropout、Kaiming 初期化、Cosine スケジュール。
**バラバラのファイルに散らばっています**。1 つの分類器を訓練するために、5 つのレッスンからコピペして手で配線する必要がある状態。

**フレームワーク**はこの問題を解決します：

- **PyTorch** は `nn.Module`、`nn.Sequential`、`optim.Adam`、`DataLoader`、訓練ループのパターンを提供
- **TensorFlow** は `keras.Layer`、`keras.Sequential`、`keras.optimizers.Adam`

これらは魔法ではなく、**部品を組み合わせて訓練・評価を可能にする組織化パターン**です。

このレッスンでは、Python 約 500 行・外部依存なし（NumPy すら不要）で同じものを作ります。
完成すれば「`model = nn.Sequential(...)` と書いたとき、内部で何が起きているか」が完全に分かるようになります。なぜ `model.train()` と `model.eval()` が必要か、なぜ `optimizer.zero_grad()` が独立した呼び出しか——**全部、自分で作ったから**分かる。

ゴールは次の4つです。

- Module・Linear・ReLU・Sigmoid・Dropout・BatchNorm・Sequential・損失関数・SGD/Adam・DataLoader を含む完全なフレームワークを 500 行で構築する
- Module の抽象（forward/backward/parameters）と train/eval モード切り替えがなぜ必要かを説明できる
- すべての部品を訓練ループに配線し、4 層ネットで円分類を実際に学習させる
- 自作の各部品が PyTorch のどの API に対応するかを 1:1 で対応付けられる

---

# 1. Module 抽象 — フレームワークの基底

PyTorch の全層は `nn.Module` を継承します。Module には 3 つの責務があります：

1. **`forward(x)`**：入力から出力を計算
2. **`parameters()`**：訓練可能な全重みを返す
3. **`backward(grad)`**：勾配を計算（PyTorch では autograd が自動、自作では明示）

Linear も ReLU も Dropout も BatchNorm も、**すべて Module**。同じインターフェース。これが「全層を均一に扱える」基盤になります。

## Sequential — Composite Pattern

`nn.Sequential` は Module を**直列に並べたコンテナ**。順伝播：Module 1 → 2 → 3。逆伝播：3 → 2 → 1。
重要なのは、**Sequential 自身も Module**であること——`forward()` も `parameters()` も `backward()` も持つ。**Module の列はそれ自体が Module**——これがコンポジットパターン。

## 訓練モードと評価モード

- **Dropout**：訓練時はランダムに 0、評価時は素通し
- **BatchNorm**：訓練時はバッチ統計、評価時は移動平均

`train()` と `eval()` メソッドが全 Module の `training` フラグを切り替える。`model.eval()` 忘れは深層学習で**最も多いバグ**の 1 つ。

---

# 2. 訓練ループの全体像

すべての部品がどう繋がるかを 1 枚で見ます。

```{=latex}
\begin{center}
\begin{tikzpicture}[
  scale=0.95, font=\scriptsize,
  box/.style={draw, rounded corners=2pt, minimum height=8mm, minimum width=18mm, align=center, font=\scriptsize\bfseries},
  layer/.style={draw, fill=blue!10, minimum height=7mm, minimum width=11mm, font=\scriptsize},
  fwd/.style={->, blue, thick},
  bwd/.style={->, red!70, thick, dashed},
  upd/.style={->, green!50!black, thick}
]
  % DataLoader
  \node[box, fill=gray!15] (dl) at (-5.5, 0) {DataLoader\\(batch, shuffle)};

  % Model (Sequential) — 内部の層を 4 つ描く
  \node[box, fill=purple!10, minimum width=58mm, minimum height=18mm] (model) at (0, 0)
    {\textbf{Model (Sequential)}};
  \node[layer] (L1) at (-2.0, 0) {Linear};
  \node[layer] (A1) at (-0.7, 0) {ReLU};
  \node[layer] (L2) at (0.7, 0)  {Linear};
  \node[layer] (S)  at (2.0, 0)  {Sigmoid};

  % Loss
  \node[box, fill=orange!15] (loss) at (5.5, 0) {Loss\\(BCE / MSE)};

  % Optimizer
  \node[box, fill=green!15, minimum width=35mm] (opt) at (0, -3.0) {Optimizer\\(SGD / Adam)};

  % forward arrows（青）
  \draw[fwd] (dl) -- node[above, font=\tiny]{$x$} (L1);
  \draw[fwd] (L1) -- (A1);
  \draw[fwd] (A1) -- (L2);
  \draw[fwd] (L2) -- (S);
  \draw[fwd] (S)  -- node[above, font=\tiny]{$\hat{y}$} (loss);

  % backward arrows（赤、上側）
  \draw[bwd] (loss.north) ++(0, 0.05) to[bend left=20]
    node[above, font=\tiny]{$\partial L/\partial \hat{y}$} (S.north);
  \draw[bwd] (S.north) ++(0, 0.05) to[bend left=20] (L2.north);
  \draw[bwd] (L2.north) ++(0, 0.05) to[bend left=20] (A1.north);
  \draw[bwd] (A1.north) ++(0, 0.05) to[bend left=20] (L1.north);

  % parameters / grads（緑、Model ↔ Optimizer）
  \draw[upd] (model.south) ++(-1.0, 0) -- node[left, font=\tiny, align=right]{params\\+ grads} ($(opt.north)+(-1.0, 0)$);
  \draw[upd] ($(opt.north)+(1.0, 0)$) -- node[right, font=\tiny, align=left]{updated\\params} ($(model.south)+(1.0, 0)$);

  % 凡例
  \node[font=\tiny] at (-5.2, -2.4) {\textcolor{blue}{$\to$}};
  \node[font=\tiny, anchor=west] at (-5.0, -2.4) {forward（順伝播）};
  \node[font=\tiny] at (-5.2, -2.85) {\textcolor{red!70}{$\dashleftarrow$}};
  \node[font=\tiny, anchor=west] at (-5.0, -2.85) {backward（逆伝播・勾配）};
  \node[font=\tiny] at (-5.2, -3.3) {\textcolor{green!50!black}{$\to$}};
  \node[font=\tiny, anchor=west] at (-5.0, -3.3) {step / zero\_grad};

  % ループ
  \draw[gray!60, ->, dashed]
    (opt.east) -- ++(4.5, 0) -- ++(0, 3.0) -- (dl |- 0, 2.5) -- (dl.north)
    node[midway, above, font=\tiny, sloped]{次バッチ};
\end{tikzpicture}
\end{center}
```

**読み方**：

- **青矢印（forward）**：DataLoader からバッチが Model に流れ、各 Module を順に通って予測 $\hat{y}$ になり、Loss に渡される。
- **赤矢印（backward）**：Loss が勾配 $\partial L/\partial \hat{y}$ を返し、Model の各 Module を**逆順**に通って各層の重み勾配を計算。
- **緑矢印（step/zero_grad）**：Optimizer は Model の `parameters()` から重みと勾配を受け取り、更新後の重みを書き戻す。

訓練 1 ステップ＝この 5 工程：`zero_grad` → `forward` → `loss` → `backward` → `step`。

---

# 3. 各部品と PyTorch の対応

| 自作（Python 500 行） | PyTorch | 役割 |
|---|---|---|
| `Module` 基底クラス | `torch.nn.Module` | forward/backward/parameters の共通インターフェース |
| `Linear(fan_in, fan_out)` | `nn.Linear` | $Wx + b$ |
| `ReLU`, `Sigmoid`, `Tanh` | `nn.ReLU`, `nn.Sigmoid`, `nn.Tanh` | 活性化 |
| `Dropout(p)` | `nn.Dropout` | 訓練時にランダムマスク |
| `BatchNorm(size)` | `nn.BatchNorm1d` | バッチ正規化 |
| `Sequential(*modules)` | `nn.Sequential` | Module を直列に並べる |
| `MSELoss`, `BCELoss` | `nn.MSELoss`, `nn.BCELoss` | 損失関数 |
| `SGD`, `Adam` | `torch.optim.SGD`, `torch.optim.Adam` | 重み更新 |
| `DataLoader(data, batch_size)` | `torch.utils.data.DataLoader` | バッチ化＋シャッフル |
| `model.train()` / `model.eval()` | 同名 | Dropout/BN のモード切り替え |
| `optimizer.zero_grad()` | 同名 | 勾配リセット |
| `loss.backward()` | 同名 | 損失から勾配を遡って計算 |
| `optimizer.step()` | 同名 | パラメータ更新 |

**1 対 1 で対応します**。PyTorch を読むときに「内部で何が起きているか」が即座にわかる状態を目指す。

---

# Build It — 自分の手で作る

## Module 基底クラス

```python
class Module:
    def __init__(self):
        self.training = True

    def forward(self, x):  raise NotImplementedError
    def backward(self, grad):  raise NotImplementedError
    def parameters(self):  return []

    def train(self):  self.training = True
    def eval(self):   self.training = False
```

## Linear 層

$Wx + b$ を計算し、逆伝播で重み・バイアス・入力の勾配をすべて返す。

```python
import math, random

class Linear(Module):
    def __init__(self, fan_in, fan_out):
        super().__init__()
        std = math.sqrt(2.0 / fan_in)                    # Kaiming 初期化
        self.weights = [[random.gauss(0, std) for _ in range(fan_in)]
                        for _ in range(fan_out)]
        self.biases = [0.0] * fan_out
        self.weight_grads = [[0.0] * fan_in for _ in range(fan_out)]
        self.bias_grads = [0.0] * fan_out
        self.fan_in, self.fan_out = fan_in, fan_out
        self.input = None

    def forward(self, x):
        self.input = x
        return [self.biases[i] + sum(self.weights[i][j] * x[j] for j in range(self.fan_in))
                for i in range(self.fan_out)]

    def backward(self, grad):
        input_grad = [0.0] * self.fan_in
        for i in range(self.fan_out):
            self.bias_grads[i] += grad[i]
            for j in range(self.fan_in):
                self.weight_grads[i][j] += grad[i] * self.input[j]
                input_grad[j]            += grad[i] * self.weights[i][j]
        return input_grad

    def parameters(self):
        params = []
        for i in range(self.fan_out):
            for j in range(self.fan_in):
                params.append((self.weights, i, j, self.weight_grads))
            params.append((self.biases, i, None, self.bias_grads))
        return params
```

`parameters()` が返すタプル `(container, i, j, grad_container)` は Optimizer が「どこを更新すべきか」を知るためのアドレス情報。`j` が `None` ならバイアス（1 次元）、それ以外なら重み行列（2 次元）。

## 活性化 Module

```python
class ReLU(Module):
    def forward(self, x):
        self.mask = [1.0 if v > 0 else 0.0 for v in x]
        return [max(0.0, v) for v in x]

    def backward(self, grad):
        return [g * m for g, m in zip(grad, self.mask)]


class Sigmoid(Module):
    def forward(self, x):
        self.output = [1.0 / (1.0 + math.exp(-max(-500, min(500, v)))) for v in x]
        return self.output

    def backward(self, grad):
        return [g * o * (1 - o) for g, o in zip(grad, self.output)]
```

## Dropout — train/eval で挙動が違う典型

```python
class Dropout(Module):
    def __init__(self, p=0.5):
        super().__init__()
        self.p = p
        self.mask = None

    def forward(self, x):
        if not self.training:                            # ← eval 時は素通し
            return x
        self.mask = [0.0 if random.random() < self.p else 1.0 / (1 - self.p)
                     for _ in x]
        return [v * m for v, m in zip(x, self.mask)]

    def backward(self, grad):
        if self.mask is None:
            return grad
        return [g * m for g, m in zip(grad, self.mask)]
```

## Sequential — コンポジットパターン

```python
class Sequential(Module):
    def __init__(self, *modules):
        super().__init__()
        self.modules = list(modules)

    def forward(self, x):
        for m in self.modules: x = m.forward(x)
        return x

    def backward(self, grad):
        for m in reversed(self.modules): grad = m.backward(grad)
        return grad

    def parameters(self):
        return [p for m in self.modules for p in m.parameters()]

    def train(self):
        self.training = True
        for m in self.modules: m.train()

    def eval(self):
        self.training = False
        for m in self.modules: m.eval()
```

**`train()` と `eval()` が全 Module に再帰的に伝搬する**——これが `model.eval()` を 1 回呼べば Dropout も BN も同時に切り替わる仕組み。

## 損失関数

```python
class MSELoss:
    def __call__(self, pred, target):
        self.pred, self.target = pred, target
        n = len(pred)
        self.loss = sum((p - t) ** 2 for p, t in zip(pred, target)) / n
        return self.loss

    def backward(self):
        n = len(self.pred)
        return [2 * (p - t) / n for p, t in zip(self.pred, self.target)]


class BCELoss:
    def __call__(self, pred, target):
        self.pred, self.target = pred, target
        eps, n = 1e-7, len(pred)
        self.loss = sum(
            -(t * math.log(max(eps, min(1 - eps, p)))
              + (1 - t) * math.log(max(eps, min(1 - eps, 1 - p))))
            for p, t in zip(pred, target)
        ) / n
        return self.loss

    def backward(self):
        eps, n = 1e-7, len(self.pred)
        return [(-t / max(eps, p) + (1 - t) / max(eps, 1 - p)) / n
                for p, t in zip(self.pred, self.target)]
```

## SGD と Adam

```python
class SGD:
    def __init__(self, parameters, lr=0.01):
        self.params, self.lr = parameters, lr

    def step(self):
        for container, i, j, grads in self.params:
            if j is None: container[i]    -= self.lr * grads[i]
            else:         container[i][j] -= self.lr * grads[i][j]

    def zero_grad(self):
        for container, i, j, grads in self.params:
            if j is None: grads[i]    = 0.0
            else:         grads[i][j] = 0.0


class Adam:
    def __init__(self, parameters, lr=0.001, beta1=0.9, beta2=0.999, eps=1e-8):
        self.params = parameters
        self.lr, self.b1, self.b2, self.eps = lr, beta1, beta2, eps
        self.t = 0
        self.m = [0.0] * len(parameters)
        self.v = [0.0] * len(parameters)

    def step(self):
        self.t += 1
        for idx, (container, i, j, grads) in enumerate(self.params):
            g = grads[i] if j is None else grads[i][j]
            self.m[idx] = self.b1 * self.m[idx] + (1 - self.b1) * g
            self.v[idx] = self.b2 * self.v[idx] + (1 - self.b2) * g * g
            m_hat = self.m[idx] / (1 - self.b1 ** self.t)
            v_hat = self.v[idx] / (1 - self.b2 ** self.t)
            update = self.lr * m_hat / (math.sqrt(v_hat) + self.eps)
            if j is None: container[i]    -= update
            else:         container[i][j] -= update

    def zero_grad(self):
        for container, i, j, grads in self.params:
            if j is None: grads[i]    = 0.0
            else:         grads[i][j] = 0.0
```

`parameters()` がアドレス情報を返すので、Optimizer は**ネットの構造を知らずに**重みを更新できます——Linear だろうが Conv だろうが Adam の中身は変わらない。

## DataLoader

```python
class DataLoader:
    def __init__(self, data, batch_size=32, shuffle=True):
        self.data, self.batch_size, self.shuffle = data, batch_size, shuffle

    def __iter__(self):
        idxs = list(range(len(self.data)))
        if self.shuffle: random.shuffle(idxs)
        for s in range(0, len(idxs), self.batch_size):
            batch = [self.data[i] for i in idxs[s:s + self.batch_size]]
            yield [b[0] for b in batch], [b[1] for b in batch]
```

## 配線して訓練する

```python
def make_circle_data(n=500, seed=42):
    random.seed(seed)
    return [(([x := random.uniform(-2, 2), y := random.uniform(-2, 2)]),
             [1.0 if x*x + y*y < 1.5 else 0.0]) for _ in range(n)]

model = Sequential(
    Linear(2, 16), ReLU(),
    Linear(16, 16), ReLU(),
    Linear(16, 8), ReLU(),
    Linear(8, 1), Sigmoid(),
)
criterion = BCELoss()
optimizer = Adam(model.parameters(), lr=0.01)

data = make_circle_data(500)
loader = DataLoader(data[:400], batch_size=16, shuffle=True)

model.train()
for epoch in range(100):
    for xs, ys in loader:
        for x, t in zip(xs, ys):
            pred = model.forward(x)
            criterion(pred, t)
            optimizer.zero_grad()                        # ← 勾配リセット
            grad = criterion.backward()                  # ← 損失から勾配を返す
            model.backward(grad)                         # ← Module を逆順に伝播
            optimizer.step()                             # ← 重み更新

model.eval()                                             # ← Dropout/BN を評価モードに
# テストデータで評価...
```

**訓練 1 ステップの 5 工程**：`zero_grad → forward → loss → backward → step`。
このパターンは PyTorch でも完全に同じです。

---

# Use It — PyTorch との完全対応

```python
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

model = nn.Sequential(
    nn.Linear(2, 16),  nn.ReLU(),
    nn.Linear(16, 16), nn.ReLU(),
    nn.Linear(16, 8),  nn.ReLU(),
    nn.Linear(8, 1),   nn.Sigmoid(),
)
criterion = nn.BCELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

for epoch in range(100):
    model.train()
    for inputs, targets in dataloader:
        optimizer.zero_grad()
        preds = model(inputs)
        loss = criterion(preds, targets)
        loss.backward()                                  # autograd が backward を実行
        optimizer.step()

model.eval()
with torch.no_grad():
    test_preds = model(test_inputs)
```

**完全に同じ構造**。`Sequential`、`Linear`、`ReLU`、`Sigmoid`、`BCELoss`、`Adam`、`zero_grad`、`backward`、`step`、`train`、`eval`——名前も役割も同じ。

違いは PyTorch が：

- **autograd** を自動で行う（各 Module で `backward()` を手書きしなくて良い）
- **GPU で動く**（テンソルが CUDA カーネルで処理される）
- **何年もの最適化**を経ている（メモリ管理、混合精度、分散学習対応）

しかし**骨組みは同じ**。今 PyTorch のコードを読むと、各行で何が起きているか正確にわかる——それが Phase 3 の目的でした。

---

# AIとのつながり

| 概念 | どこで使われるか |
|---|---|
| Module 抽象 | PyTorch, TensorFlow, JAX/Flax の中核設計 |
| Sequential / コンポジット | あらゆるネットの構築ブロック |
| Forward/Backward 分離 | autograd の基礎、効率的なメモリ管理に必須 |
| `parameters()` 列挙 | Optimizer がアーキテクチャ非依存である理由 |
| `train()`/`eval()` 切り替え | Dropout・BN を正しく動かすための共通 API |
| DataLoader | バッチ化・シャッフル・並列読み込み、訓練効率の根幹 |
| zero_grad の独立性 | 勾配累積（大バッチを小バッチで実現）を可能にする |

---

# 演習

1. **SoftmaxCrossEntropyLoss** クラスを追加して多クラス分類に対応せよ。3 クラス螺旋データセットで検証。
2. Optimizer に `set_lr()` メソッドを追加し、Lesson 09 の cosine スケジュールを配線。Warmup + Cosine で円分類を訓練し、定数 lr と比較。
3. Sequential に `save()` と `load()` を追加して、全重みを JSON にシリアライズ／復元。ロード後のモデルが元と同じ予測を出すことを確認。
4. Adam に `weight_decay` パラメータを追加（**AdamW**にする）。decay=0 と decay=0.01 で比較。
5. サンプルごとの訓練ループを**ミニバッチ勾配累積**に書き換え（バッチ全体の勾配を合算してから 1 回 step）。収束速度が変わるか測定。

---

# 用語集

| 用語 | よく言われる説明 | 本当の意味 |
|---|---|---|
| Module | 「層」 | フレームワークの基底抽象——forward/backward/parameters を持つもの全て |
| Sequential | 「層を順に積む」 | Module を直列に並べ、forward は順・backward は逆順に適用するコンテナ |
| 順伝播 | 「ネットを実行」 | 入力を各 Module に順に通して出力を計算する |
| 逆伝播 | 「勾配を計算」 | 損失勾配を逆順に各 Module に通し、パラメータ勾配を計算する |
| パラメータ | 「訓練可能な重み」 | Optimizer が更新できる全ての値——重みとバイアス |
| Optimizer | 「重みを更新するもの」 | 勾配から重み更新を計算するアルゴリズム（SGD・Adam ほか） |
| DataLoader | 「データを供給するもの」 | データをバッチに分割し、エポックごとにシャッフルするイテレータ |
| 訓練モード | 「`model.train()`」 | Dropout 有効、BN がバッチ統計を使う状態 |
| 評価モード | 「`model.eval()`」 | Dropout 無効、BN が移動平均を使う状態 |
| zero_grad | 「勾配をクリア」 | 次バッチ計算前に全パラメータ勾配を 0 にリセット |

---

# さらに学ぶ

- Paszke et al. (2019): "PyTorch: An Imperative Style, High-Performance Deep Learning Library" — PyTorch 設計論文
- Chollet (2021): "Deep Learning with Python, 2nd Ed." — Chapter 3 で Keras 内部を同じ Module 抽象で解説
- [karpathy/micrograd](https://github.com/karpathy/micrograd) — 100 行の autograd エンジン、Lesson 03 の発展形
- [tiny-dnn](https://github.com/tiny-dnn/tiny-dnn) — C++ ヘッダオンリーの深層学習フレームワーク、内部構造を読むのに最適
