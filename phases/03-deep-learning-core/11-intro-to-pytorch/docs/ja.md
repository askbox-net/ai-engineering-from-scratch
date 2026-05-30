---
title: "PyTorch 入門 — みんなが実際に使っているエンジン"
subtitle: "ピストンとクランクシャフトからエンジンを組み立てた。今度はみんなが実際に運転している車を学ぶ"
author: "AI Engineering from Scratch — Phase 3 / Lesson 11"
lang: ja
---

# はじめに — なぜ PyTorch か

Lesson 10 で動くミニフレームワークを作りました。Linear・ReLU・Dropout・BatchNorm・Adam・DataLoader、そして訓練ループ。4 層ネットで円分類を Python だけで訓練できる——これは大きな達成です。

しかしこれは PyTorch より**500 倍遅い**。

| 項目 | 自作ミニフレームワーク | PyTorch |
|---|---|---|
| MNIST MLP の 1 エポック | ~300 秒 | ~0.5 秒 |
| ResNet-50 on ImageNet | ~3,000 時間（メモリ不足で完走不能） | ~6 時間（A100 1 枚） |
| GPU 対応 | なし | CUDA・ROCm・MPS |
| autograd | 各 Module に backward() を手書き | テープベースで自動 |
| 数値精度 | float（Python） | float32/16/bfloat16、混合精度対応 |
| 分散学習 | なし | DDP・FSDP・DeepSpeed |

差は速度だけではありません。自作には GPU サポートも自動微分もシリアライズも混合精度もない。
**PyTorch はそれらをすべて埋めながら、あなたが既に作った同じ概念モデル**（Module、forward、parameters、backward、optimizer.step）**をそのまま使えます**。

ゴールは次の4つです。

- PyTorch の `nn.Module`・`nn.Sequential`・autograd でニューラルネットを構築・訓練する
- テンソル、GPU 高速化、標準訓練ループ（zero_grad → forward → loss → backward → step）を使いこなす
- 自作ミニフレームワークの各部品を PyTorch の対応 API に 1 対 1 で翻訳する
- 同じタスクで自作と PyTorch の訓練速度を測定・比較する

---

# 1. なぜ PyTorch が勝ったか

2015 年の TensorFlow は**静的計算グラフ**：先にグラフを定義し、コンパイルしてからデータを流す。デバッグは可視化されたグラフを睨むしかなく、アーキテクチャを変えるとグラフを 0 から作り直し。

2017 年に出た PyTorch は哲学が違いました——**Eager Execution（即時実行）**。`y = model(x)` は「グラフにノードを追加」ではなく、**その場で y を計算する**。だから `print()` も `pdb` も `if/else` も普通の Python として動く。

結果、ML 研究論文での PyTorch シェアは **2017 年の 7% から 2022 年の 75% 超**へ。Meta、OpenAI、Anthropic、Hugging Face——主要企業がすべて PyTorch を採用。TensorFlow 2.x は Eager Execution を後追い導入し、**PyTorch の設計が正しかったと暗に認めた**ことになりました。

教訓：**開発者体験は複利で効く**。10% 遅くてもデバッグが 50% 速いフレームワークが勝つ。

---

# 2. Tensor — 型・形・デバイスを持つ多次元配列

```python
import torch

x = torch.zeros(3, 4)              # shape: (3, 4), dtype: float32, device: cpu
x = torch.randn(2, 3, 224, 224)    # RGB 画像 2 枚のバッチ
x = torch.tensor([1, 2, 3])         # Python リストから
```

## Shape・dtype・device

**Shape**：次元数。スカラー `()`、ベクトル `(n,)`、行列 `(m, n)`、画像バッチ `(B, C, H, W)`。

**Dtype**：精度とメモリのトレードオフ。

| dtype | ビット | 範囲 | 用途 |
|---|---|---|---|
| float32 | 32 | 約 7 桁 | デフォルト訓練 |
| float16 | 16 | 約 3.3 桁 | 混合精度 |
| bfloat16 | 16 | float32 と同じ範囲、精度低 | LLM 訓練 |
| int8 | 8 | -128〜127 | 量子化推論 |

**Device**：計算がどこで起こるか。

```python
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
x = torch.randn(3, 4, device=device)
x = x.to("cuda")
x = x.cpu()
```

**全演算は同一デバイス上のテンソルが必要**。PyTorch 初心者が一番遭遇するエラー：
`RuntimeError: Expected all tensors to be on the same device`。
解決策は計算前に全部同じデバイスへ。

## 形状操作はメタデータ書き換えだけ（定数時間）

```python
x = torch.randn(2, 3, 4)
x.view(2, 12)        # 連続メモリのみ
x.reshape(6, 4)      # 必要なら copy する
x.permute(2, 0, 1)   # 次元の並べ替え
x.unsqueeze(0)       # 次元追加: (1, 2, 3, 4)
x.squeeze()          # サイズ 1 の次元を削除
```

---

# 3. Autograd — テープベース自動微分

自作では各 Module に `backward()` を手書きしました。PyTorch は不要——**順伝播中、全演算を「テープ」に記録**し、`.backward()` でテープを**逆再生**して勾配を自動計算します。

```{=latex}
\begin{center}
\begin{tikzpicture}[
  scale=0.95, font=\scriptsize,
  leaf/.style={draw, circle, fill=blue!15, minimum size=9mm, font=\scriptsize},
  op/.style={draw, rounded corners=1pt, fill=purple!15, minimum height=7mm, minimum width=11mm, font=\scriptsize\bfseries},
  outnode/.style={draw, rounded corners=1pt, fill=orange!20, minimum height=7mm, minimum width=11mm, font=\scriptsize\bfseries},
  fwd/.style={->, blue, thick},
  bwd/.style={->, red!70, thick, dashed}
]
  % --- 上段：forward でテープに記録 ---
  \node[font=\bfseries] at (-5.6, 2.0) {Forward};
  \node[font=\tiny, gray] at (-5.6, 1.5) {(テープに記録)};

  \node[leaf] (x) at (-3.6, 2.0) {$x$};
  \node[leaf] (w) at (-3.6, 0.6) {$w$};
  \node[leaf] (b) at (0.0, 2.6) {$b$};
  \node[op]   (mul) at (-1.4, 1.3) {$\times$};
  \node[op]   (add) at (1.2, 1.3) {$+$};
  \node[op]   (relu) at (3.4, 1.3) {ReLU};
  \node[outnode]  (loss) at (5.7, 1.3) {Loss};

  \draw[fwd] (x) -- (mul);
  \draw[fwd] (w) -- (mul);
  \draw[fwd] (mul) -- node[above, font=\tiny]{$wx$} (add);
  \draw[fwd] (b) -- (add);
  \draw[fwd] (add) -- node[above, font=\tiny]{$z$} (relu);
  \draw[fwd] (relu) -- node[above, font=\tiny]{$a$} (loss);

  % --- 下段：backward でテープを逆再生 ---
  \node[font=\bfseries] at (-5.6, -2.4) {Backward};
  \node[font=\tiny, gray] at (-5.6, -2.85) {(\texttt{.backward()})};

  \node[leaf] (gx) at (-3.6, -2.4) {$\nabla x$};
  \node[leaf, fill=green!20] (gw) at (-3.6, -3.8) {$\nabla w$};
  \node[leaf, fill=green!20] (gb) at (0.0, -1.8) {$\nabla b$};
  \node[op]   (gmul) at (-1.4, -3.1) {$\times'$};
  \node[op]   (gadd) at (1.2, -3.1) {$+'$};
  \node[op]   (grelu) at (3.4, -3.1) {ReLU$'$};
  \node[outnode]  (gloss) at (5.7, -3.1) {$\nabla L = 1$};

  \draw[bwd] (gloss) -- node[above, font=\tiny]{$\partial L/\partial a$} (grelu);
  \draw[bwd] (grelu) -- node[above, font=\tiny]{$\partial L/\partial z$} (gadd);
  \draw[bwd] (gadd)  -- (gb);
  \draw[bwd] (gadd)  -- node[above, font=\tiny]{} (gmul);
  \draw[bwd] (gmul)  -- (gx);
  \draw[bwd] (gmul)  -- (gw);

  % --- 中央矢印（テープの再生） ---
  \draw[->, gray!70, thick, dotted]
    (5.7, 0.7) -- node[right, font=\tiny, align=left]{テープを\\逆順に\\再生} (5.7, -2.4);

  % 注釈
  \node[font=\tiny, gray, align=center] at (0, -4.6)
    {青円: \texttt{requires\_grad=True} の葉テンソル \quad 紫: 演算 \quad 緑円: 勾配が蓄積される葉\\
     順伝播は全演算をテープに記録、\texttt{.backward()} がテープを逆再生して全勾配を自動計算};
\end{tikzpicture}
\end{center}
```

```python
x = torch.randn(3, requires_grad=True)
y = x ** 2 + 3 * x
z = y.sum()
z.backward()
print(x.grad)        # dz/dx = 2x + 3
```

## Autograd の 3 つのルール

1. **`requires_grad=True` の葉テンソルだけ勾配を貯める**——中間値は記憶されるが累積はされない
2. **勾配はデフォルトで累積**——次バッチ前に `optimizer.zero_grad()` を呼ぶ
3. **`torch.no_grad()` で勾配追跡を無効化**——評価時は必ず使う（メモリ・速度の両方で得）

---

# 4. nn.Module — 自動パラメータ登録

```python
import torch.nn as nn

class MLP(nn.Module):
    def __init__(self, in_dim, hidden, out_dim):
        super().__init__()
        self.layer1 = nn.Linear(in_dim, hidden)
        self.relu = nn.ReLU()
        self.layer2 = nn.Linear(hidden, out_dim)

    def forward(self, x):
        x = self.layer1(x)
        x = self.relu(x)
        x = self.layer2(x)
        return x
```

`__init__` 内で `nn.Module` や `nn.Parameter` を属性に代入すると**自動登録**されます。
`model.parameters()` が再帰的に全パラメータを集めるので、自作のように手動でリストを組む必要はありません。

## 主要ビルディングブロック

| Module | 役割 | パラメータ数 |
|---|---|---|
| `nn.Linear(in, out)` | $Wx + b$ | `in*out + out` |
| `nn.Conv2d(in_c, out_c, k)` | 2D 畳み込み | `in_c*out_c*k*k + out_c` |
| `nn.BatchNorm1d(D)` | バッチ正規化 | `2*D` |
| `nn.LayerNorm(D)` | 層正規化 | `2*D` |
| `nn.Dropout(p)` | ランダムマスク | 0 |
| `nn.ReLU()` / `nn.GELU()` | 活性化 | 0 |
| `nn.Embedding(V, D)` | 埋め込みルックアップ | `V*D` |

---

# 5. 損失関数とオプティマイザ

## 損失関数（`torch.nn` から）

| Loss | タスク | 入力 |
|---|---|---|
| `nn.MSELoss()` | 回帰 | 任意の形 |
| `nn.CrossEntropyLoss()` | 多クラス分類 | **logits**（softmax 不要）|
| `nn.BCEWithLogitsLoss()` | 二値分類 | **logits**（sigmoid 不要）|
| `nn.L1Loss()` | 回帰（ロバスト） | 任意 |
| `nn.CTCLoss()` | 系列アライメント | log 確率 |

**よくあるミス**：`CrossEntropyLoss` は内部で `LogSoftmax + NLLLoss` を計算します。**生の logits を渡してください**——softmax 済みを渡すと勾配が静かに壊れます。

## オプティマイザ（`torch.optim` から）

| Optimizer | いつ使う | 典型 lr |
|---|---|---|
| `SGD(params, lr, momentum)` | CNN・チューニング済みパイプライン | 0.01〜0.1 |
| `Adam(params, lr)` | 迷ったらこれ | $10^{-3}$ |
| `AdamW(params, lr, weight_decay)` | Transformer・ファインチューニング | $10^{-4}$〜$10^{-3}$ |
| `LBFGS(params)` | 小規模・2 次法 | 1.0 |

---

# 6. 訓練ループ — 5 ステップは変わらない

PyTorch の訓練ループは**常に同じ 5 ステップ**：

```python
for epoch in range(num_epochs):
    model.train()
    for inputs, targets in train_loader:
        inputs, targets = inputs.to(device), targets.to(device)
        optimizer.zero_grad()                  # ① 勾配リセット
        outputs = model(inputs)                # ② forward
        loss = criterion(outputs, targets)     # ③ 損失
        loss.backward()                        # ④ backward（autograd）
        optimizer.step()                       # ⑤ 重み更新
```

**GPT-4 も Stable Diffusion も LLaMA も、この 5 行で訓練されました**。
アーキテクチャは変わる。データは変わる。**この 5 行は変わらない**。

---

# 7. GPU 訓練と混合精度

## GPU 移動

```python
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)

for inputs, targets in loader:
    inputs, targets = inputs.to(device), targets.to(device)
    # ... 訓練 5 ステップ
```

## 混合精度（Mixed Precision）

A100/H100/RTX 4090 などの最新 GPU では、float16 で順・逆伝播を計算し float32 のマスター重みを保つことで**メモリ半減・スループット倍増**：

```python
from torch.amp import autocast, GradScaler

scaler = GradScaler()
for inputs, targets in loader:
    with autocast(device_type="cuda"):
        outputs = model(inputs)
        loss = criterion(outputs, targets)
    scaler.scale(loss).backward()              # スケールして逆伝播
    scaler.step(optimizer)
    scaler.update()
    optimizer.zero_grad()
```

---

# 8. 自作 vs PyTorch vs JAX

| 特性 | 自作 (Lesson 10) | PyTorch | JAX |
|---|---|---|---|
| 自動微分 | 手書き `backward()` | テープベース autograd | 関数変換 |
| 実行モデル | Eager (Python) | Eager (C++ カーネル) | トレース + JIT |
| GPU 対応 | なし | CUDA / ROCm / MPS | CUDA / TPU |
| 速度（MNIST MLP） | 300 秒/エポック | 0.5 秒/エポック | 0.3 秒/エポック |
| Module 系 | 自作 Module | `nn.Module` | 関数（Flax/Equinox） |
| デバッグ | `print()` | `print()`、`pdb`、`breakpoint()` | JIT で print が消える |
| エコシステム | なし | HF・Lightning・timm | Flax・Optax・Orbax |
| 学習コスト | 自作なので 0 | 中 | 高（関数型） |
| 実運用 | おもちゃ | Meta・OpenAI・Anthropic・HF | Google DeepMind・Midjourney |

---

# Build It — MNIST を素の PyTorch だけで

`torchvision.datasets` も高レベルラッパーも使いません。生のバイナリを自前で読みます。

## ステップ 1：MNIST を生ファイルから読み込む

```python
import torch
import torch.nn as nn
import struct, gzip, urllib.request, os

def download_mnist(path="./mnist_data"):
    base = "https://storage.googleapis.com/cvdf-datasets/mnist/"
    files = ["train-images-idx3-ubyte.gz", "train-labels-idx1-ubyte.gz",
             "t10k-images-idx3-ubyte.gz",  "t10k-labels-idx1-ubyte.gz"]
    os.makedirs(path, exist_ok=True)
    for f in files:
        p = os.path.join(path, f)
        if not os.path.exists(p):
            urllib.request.urlretrieve(base + f, p)

def load_images(filepath):
    with gzip.open(filepath, "rb") as f:
        magic, num, rows, cols = struct.unpack(">IIII", f.read(16))
        data = f.read()
        images = torch.frombuffer(bytearray(data), dtype=torch.uint8)
        return images.reshape(num, rows * cols).float() / 255.0

def load_labels(filepath):
    with gzip.open(filepath, "rb") as f:
        magic, num = struct.unpack(">II", f.read(8))
        return torch.frombuffer(bytearray(f.read()), dtype=torch.uint8).long()
```

## ステップ 2：モデル定義

3 層 MLP（784 → 256 → 128 → 10）、Dropout つき。**出力は 10 個の生 logits**——softmax は付けない（`CrossEntropyLoss` が内部で処理）。

```python
class MNISTModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(784, 256), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(128, 10),
        )
    def forward(self, x):
        return self.net(x)
```

パラメータ数：`784*256 + 256 + 256*128 + 128 + 128*10 + 10 = 235,146`。GPT-2 small は 124M なので、これは現代基準でごく小さい——だから秒単位で訓練できる。

## ステップ 3：訓練ループと評価

```python
def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss, correct, total = 0, 0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * images.size(0)
        correct += outputs.argmax(1).eq(labels).sum().item()
        total += labels.size(0)
    return total_loss / total, correct / total

def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0, 0, 0
    with torch.no_grad():                                # ← 重要：勾配計算を無効化
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            total_loss += criterion(outputs, labels).item() * images.size(0)
            correct += outputs.argmax(1).eq(labels).sum().item()
            total += labels.size(0)
    return total_loss / total, correct / total
```

## ステップ 4：配線

```python
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
download_mnist()
train_x = load_images("./mnist_data/train-images-idx3-ubyte.gz")
train_y = load_labels("./mnist_data/train-labels-idx1-ubyte.gz")
test_x  = load_images("./mnist_data/t10k-images-idx3-ubyte.gz")
test_y  = load_labels("./mnist_data/t10k-labels-idx1-ubyte.gz")

train_ds = torch.utils.data.TensorDataset(train_x, train_y)
test_ds  = torch.utils.data.TensorDataset(test_x, test_y)
train_loader = torch.utils.data.DataLoader(train_ds, batch_size=64, shuffle=True)
test_loader  = torch.utils.data.DataLoader(test_ds,  batch_size=256, shuffle=False)

model = MNISTModel().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

for epoch in range(10):
    tl, ta = train_one_epoch(model, train_loader, criterion, optimizer, device)
    vl, va = evaluate(model, test_loader, criterion, device)
    print(f"Epoch {epoch+1:2d} | train {ta:.4f} | test {va:.4f}")

torch.save(model.state_dict(), "mnist_mlp.pt")          # 重み保存
```

10 エポック後の期待値：**テスト精度 ~97.8%**。CPU で約 30 秒、GPU で約 5 秒。同じネットを自作フレームワークで動かすと約 45 分。

---

# Use It — モデル保存と LR スケジュール

## state_dict で保存／復元

```python
torch.save(model.state_dict(), "model.pt")             # 保存はこれ

model = MNISTModel()
model.load_state_dict(torch.load("model.pt", weights_only=True))
model.eval()
```

**モデルオブジェクトを直接 `torch.save` してはいけません**——pickle に依存し、クラス名やパスを変えると壊れます。`state_dict()`（パラメータ名 → テンソル の OrderedDict）は移植可能。

## 学習率スケジューラ

```python
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=10)
for epoch in range(10):
    train_one_epoch(...)
    scheduler.step()                                    # optimizer.step() の後で
```

PyTorch には 15 種類以上のスケジューラ：`StepLR`、`ExponentialLR`、`CosineAnnealingLR`、`OneCycleLR`、`ReduceLROnPlateau`...全て同じ optimizer インターフェースに繋がる。

---

# AIとのつながり

| 概念 | どこで使われるか |
|---|---|
| Tensor + Autograd | 全ての深層学習フレームワークの中核 |
| nn.Module | Hugging Face Transformers、Lightning、timm が依存 |
| Mixed Precision | LLM 訓練の必須最適化、A100/H100 で本領 |
| state_dict | モデル配布の標準形式（Hugging Face Hub も内部はこれ） |
| `torch.no_grad()` | 推論サーバ・評価ループの定番 |
| DataLoader + num_workers | 大規模データ訓練のスループット改善 |
| `model.train()/eval()` | Dropout・BN の正しい挙動を保証 |

---

# 演習

1. **BatchNorm 追加**：各 Linear の後・活性化の前に `nn.BatchNorm1d` を入れる。Dropout のみと比較し、より少ないエポックで 98% に到達するか確認。
2. **LR Finder 実装**：lr を $10^{-7}$ から 1 まで指数増加させながら 1 エポック訓練。損失 vs lr をプロットし、損失が上昇直前の lr を採用。
3. **GPU + 混合精度**：`autocast` と `GradScaler` を訓練ループに追加。samples/sec を有無で比較。A100 では約 2 倍。
4. **カスタム Dataset**：Fashion-MNIST（MNIST と同形式の衣料品データ）を読み込む `Dataset` クラスを実装。同じ MLP で訓練して比較（期待 ~88% vs ~98%）。
5. **SGD + momentum + Cosine**：`SGD(lr=0.01, momentum=0.9)` で訓練。`CosineAnnealingLR` を加え、10 エポックで Adam に追いつくか比較。

---

# 用語集

| 用語 | よく言われる説明 | 本当の意味 |
|---|---|---|
| Tensor | 「多次元配列」 | 型・デバイス情報を持ち、全演算に自動微分対応が組み込まれた配列 |
| Autograd | 「自動 backprop」 | テープベース：順伝播で演算を記録、`.backward()` で逆再生して厳密な勾配を計算 |
| nn.Module | 「層」 | 任意の微分可能計算ブロックの基底。パラメータ自動登録、入れ子、train/eval 切替 |
| state_dict | 「モデル重み」 | パラメータ名 → テンソルの `OrderedDict`。移植可能なシリアライズ形式 |
| `.backward()` | 「勾配計算」 | 計算グラフを逆順にたどり、`requires_grad=True` の葉テンソルに勾配を累積 |
| `.to(device)` | 「GPU へ送る」 | 全パラメータとバッファを指定デバイス（CPU・CUDA・MPS）へ再帰的に移動 |
| DataLoader | 「データパイプライン」 | Dataset をバッチ化・シャッフル・並列読み込みするイテレータ |
| 混合精度 | 「float16 を使う」 | 順・逆を float16、マスター重みを float32 で保つ。速度倍・メモリ半 |
| Eager Execution | 「即時実行」 | 演算がその場で実行される。PyTorch を TF 1.x と分けた設計選択 |
| zero_grad | 「勾配リセット」 | 次バッチ前に全パラメータ勾配を 0 へ。PyTorch がデフォルトで勾配を累積するため必須 |

---

# さらに学ぶ

- Paszke et al. (2019): "PyTorch: An Imperative Style, High-Performance Deep Learning Library" — PyTorch 設計論文
- [PyTorch Tutorials: Learning PyTorch with Examples](https://pytorch.org/tutorials/beginner/pytorch_with_examples.html) — テンソルから `nn.Module` までの公式パス
- [PyTorch Performance Tuning Guide](https://pytorch.org/tutorials/recipes/recipes/tuning_guide.html) — 混合精度・DataLoader workers・pinned memory ほか実運用最適化
- Horace He: ["Making Deep Learning Go Brrrr"](https://horace.io/brrr_intro.html) — GPU 訓練が速い理由と PyTorch 特化の最適化戦略
