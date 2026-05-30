---
title: "JAX 入門 — 純粋関数とコンパイル"
subtitle: "PyTorch はテンソルを破壊的に変更し、TensorFlow はグラフを構築し、JAX は純粋関数をコンパイルする。最後の発想だけ、深層学習の考え方を根本から変える"
author: "AI Engineering from Scratch — Phase 3 / Lesson 12"
lang: ja
---

# はじめに — なぜ JAX か

PyTorch の使い方は知りました。`nn.Module` を定義し、`.backward()` を呼び、`optimizer.step()` を叩く。動きます。世界中の何百万人もが使っています。

しかし PyTorch には DNA レベルの制約があります——**操作を 1 つずつ、Eager に、Python の中で trace する**こと。`tensor + tensor` のたびに別のカーネル起動。訓練ステップごとに同じ Python コードを再解釈。これは 5400 億パラメータのモデルを 2,048 個の TPU で訓練するときに**致命的なオーバーヘッド**になります。

**Google DeepMind は Gemini を JAX で訓練。Anthropic は Claude を JAX で訓練**。これらは地球上で最大規模のニューラルネット訓練です。彼らが JAX を選んだ理由：**訓練ループを Python 呼び出しの列ではなく「コンパイル可能なプログラム」として扱う**から。

JAX = NumPy + 3 つの超能力：

1. **自動微分**（autograd）
2. **XLA への JIT コンパイル**（TPU/GPU 用機械語）
3. **自動ベクトル化**（vmap）

1 サンプル処理の関数を書けば、JAX が**バッチ処理 + 勾配計算 + 機械語コンパイル + 複数デバイス並列**版を返します——**元の関数を一切変えずに**。

ゴールは次の4つです。

- JAX の関数型 API（`jax.numpy`・`jax.grad`・`jax.jit`・`jax.vmap`）で純粋関数として NN を書く
- PyTorch の Eager・破壊的更新と、JAX の関数型・コンパイル型の設計差を説明する
- `jit` と `vmap` を訓練ループに適用して、素の Python より大幅に高速化する
- 簡単なネットを JAX で訓練し、明示的な状態管理を PyTorch の OO 方式と対比する

---

# 1. JAX の哲学 — 純粋関数

JAX は関数型フレームワーク。**クラスなし、可変状態なし、`.backward()` なし**。代わりに：

| PyTorch | JAX |
|---|---|
| `nn.Module` クラス（状態を持つ） | 純粋関数：`f(params, x) -> y` |
| `loss.backward()` | `jax.grad(loss_fn)(params, x, y)` |
| Eager 実行 | XLA への JIT コンパイル |
| `for x in batch:` の手動ループ | `jax.vmap(f)` で自動ベクトル化 |
| `DataParallel`／`FSDP` | `jax.pmap(f)` で自動並列化 |
| 可変な `model.parameters()` | 不変な「配列の pytree」 |

これは**スタイルの好みではなくコンパイラ制約**です。JIT コンパイルには純粋関数が必要——同じ入力なら必ず同じ出力、副作用なし。**この制約こそが 100 倍の高速化を可能にする**。

---

# 2. JAX の 4 つの関数変換

JAX の核心は、**純粋関数を別の純粋関数に変換する 4 つの「魔法」**です。これらは**組み合わせ可能**——`grad(jit(vmap(f)))` のように。

```{=latex}
\begin{center}
\begin{tikzpicture}[
  scale=0.95, font=\scriptsize,
  core/.style={draw, rounded corners=2pt, fill=blue!15, minimum height=10mm, minimum width=42mm, font=\scriptsize\bfseries, align=center},
  trans/.style={draw, rounded corners=2pt, minimum height=9mm, minimum width=40mm, font=\scriptsize, align=center},
  ar/.style={->, thick, gray!70}
]
  % 中央: pure function
  \node[core] (f) at (0, 0) {\texttt{predict(params, x)}\\1 サンプル処理・純粋関数};

  % 4 つの変換
  \node[trans, fill=red!15]    (grad) at (-5.0,  2.2) {\texttt{jax.grad(loss\_fn)}\\$\to$ 勾配を返す関数};
  \node[trans, fill=green!15]  (vmap) at ( 5.0,  2.2) {\texttt{jax.vmap(predict)}\\$\to$ バッチ処理関数};
  \node[trans, fill=orange!20] (jit)  at (-5.0, -2.2) {\texttt{jax.jit(f)}\\$\to$ XLA でコンパイル};
  \node[trans, fill=purple!15] (pmap) at ( 5.0, -2.2) {\texttt{jax.pmap(f)}\\$\to$ 複数デバイス並列};

  % 変換矢印（f から外側へ）
  \draw[ar] (f) -- (grad);
  \draw[ar] (f) -- (vmap);
  \draw[ar] (f) -- (jit);
  \draw[ar] (f) -- (pmap);

  % 説明ラベル
  \node[font=\tiny, red!70!black]   at (-2.6, 1.5) {自動微分};
  \node[font=\tiny, green!50!black] at ( 2.6, 1.5) {自動バッチ化};
  \node[font=\tiny, orange!80!black] at (-2.6, -1.5) {XLA コンパイル};
  \node[font=\tiny, purple!80] at ( 2.6, -1.5) {SPMD 並列};

  % 組み合わせ可能の注釈
  \draw[->, dashed, gray!60, thick] (vmap.south) to[bend left=15]
    node[right, font=\tiny, align=left, pos=0.4]{\texttt{jit(vmap(grad(f)))}\\\quad のように積める} (jit.east);

  % 下部キャプション
  \node[font=\tiny, gray, align=center] at (0, -3.8)
    {4 変換はすべて「純粋関数 $\to$ 純粋関数」。組み合わせて 1 行で「コンパイル済みベクトル化勾配関数」が得られる};
\end{tikzpicture}
\end{center}
```

各変換が何をするか：

- **`jax.grad`**：関数を「勾配を返す関数」へ。`d2f = jax.grad(jax.grad(f))` で 2 階微分も即座に書ける。
- **`jax.vmap`**：1 サンプル処理の関数を「バッチ処理関数」へ。`in_axes` で「どの引数のどの軸でバッチ化するか」を指定。
- **`jax.jit`**：関数を XLA で機械語にコンパイル。最初の呼び出しで trace + compile、2 回目以降は C++ 並みの速度。
- **`jax.pmap`**：関数を全 GPU/TPU に複製し、バッチを分割。**Gemini はこれで数千 TPU を扱う**。

**この組み合わせ可能性が JAX の核**。PyTorch でも個別にはできますが、JAX では**最初から組み合わさるよう設計**されています。

---

# 3. jax.numpy — 慣れ親しんだインターフェース

```python
import jax.numpy as jnp

a = jnp.array([1.0, 2.0, 3.0])
b = jnp.array([4.0, 5.0, 6.0])
c = jnp.dot(a, b)
```

関数名・ブロードキャスト・スライス——NumPy と同じ。配列は GPU/TPU 上にあり、全演算がコンパイラから trace 可能。

**致命的な違い：JAX 配列は不変**。`a[0] = 5` はできません。代わりに：

```python
a = a.at[0].set(5)
```

最初の 1 週間は奇妙に感じます。その後しっくりきます——**不変性こそが grad/jit/vmap の組み合わせ可能性を実現する**。

---

# 4. jax.grad — 関数の関数として勾配を扱う

PyTorch は勾配をテンソルに付ける（`.grad`）。JAX は**関数に勾配を付ける**：

```python
import jax

def f(x):
    return x ** 2

df = jax.grad(f)
df(3.0)                       # 6.0
```

`.backward()` の呼び出しなし。計算グラフがテンソルに保存されることもなし。**勾配は単にもう 1 つの関数**——呼び出せる、合成できる、JIT コンパイルできる。

任意階の合成：

```python
d2f = jax.grad(jax.grad(f))   # 2 階微分
d2f(3.0)                      # 2.0
```

ヤコビアン、ヘシアン——全部 `grad` の合成で書けます。PyTorch でも `torch.autograd.functional.hessian` で可能ですが、JAX では**基礎そのもの**です。

**制約**：`grad` は純粋関数のみ。`print` は trace 時に実行され消える。外部状態の変更不可。乱数も明示的なキー管理が必要。

---

# 5. jit — XLA への JIT コンパイル

```python
@jax.jit
def train_step(params, x, y):
    return loss_fn(params, x, y)
```

最初の呼び出しで JAX は関数を**trace**——演算を実行せず「どんな演算が起こるか」を記録。それを **XLA**（Accelerated Linear Algebra、Google の TPU/GPU 用コンパイラ）に渡す。XLA が演算を fusion し、無駄なメモリコピーを消し、最適化された機械語を生成。

2 回目以降は **Python を一切通らず**、C++ 速度でアクセラレータ上で動く。

| JIT が効くケース | JIT が逆効果のケース |
|---|---|
| 訓練ステップ（同じ計算を数千回） | 値依存の Python 制御フロー（`if x > 0` で x が trace 中）|
| 推論（同じモデル、別入力） | 1 回限りの計算（コンパイル時間 > 実行時間）|
| 同じ形状の入力で繰り返し呼ばれる関数 | デバッグ（trace で実際の実行が見えない）|

**制御フロー制約**は本物：

- `if/else` の代わりに **`jax.lax.cond`**
- `for` ループの代わりに **`jax.lax.scan`**

——これらはオプションではなく**コンパイルの代償**です。

---

# 6. vmap — 自動ベクトル化

1 サンプル処理の関数を書きます：

```python
def predict(params, x):
    return jnp.dot(params['w'], x) + params['b']
```

`vmap` でバッチ処理関数に変換：

```python
batch_predict = jax.vmap(predict, in_axes=(None, 0))
```

`in_axes=(None, 0)` の意味：**params はバッチしない**（共有）、**x は軸 0 でバッチ化**。
手動 `for` ループも、reshape も、バッチ次元の取り回しも不要。JAX が自動でバッチ次元を見つけて、計算全体をベクトル化します。

これは構文糖ではありません——**生成されるコードは Python ループより 10〜100 倍速い**。さらに `jit` や `grad` と組み合わせ可能：

```python
per_example_grads = jax.vmap(jax.grad(loss_fn), in_axes=(None, 0, 0))
```

**サンプルごとの勾配が 1 行**。PyTorch ではハック無しでは事実上不可能です。

---

# 7. pytrees — 普遍的データ構造

JAX は「pytree」——list、tuple、dict、配列の任意のネスト——を扱います。
モデルパラメータは pytree です：

```python
params = {
    'layer1': {'w': jnp.zeros((784, 256)), 'b': jnp.zeros(256)},
    'layer2': {'w': jnp.zeros((256, 128)), 'b': jnp.zeros(128)},
    'layer3': {'w': jnp.zeros((128, 10)),  'b': jnp.zeros(10)},
}
```

全ての JAX 変換（grad・jit・vmap）が pytree を辿れます。`jax.tree.map(f, tree)` が全葉に `f` を適用：

```python
params = jax.tree.map(lambda p, g: p - lr * g, params, grads)
```

`.parameters()` メソッドも、パラメータ登録もなし。**ツリー構造そのものがモデル**です。

---

# 8. 乱数 — グローバル状態なし

JAX には `torch.manual_seed` 相当のグローバル状態はありません。**全乱数操作に明示的な PRNG キーが必要**：

```python
key = jax.random.PRNGKey(42)
key1, key2 = jax.random.split(key)
w = jax.random.normal(key1, shape=(784, 256))
```

最初は煩わしい。しかし**マルチデバイス・コンパイル間で完全な再現性**を保証します——PyTorch がマルチ GPU で保証できないこと。

---

# 9. JAX vs PyTorch — 何を選ぶか

| 観点 | JAX | PyTorch |
|---|---|---|
| TPU | 一級市民（Google 製） | コミュニティ依存（`torch_xla`） |
| GPU | XLA 経由で良好 | 最高クラス（ネイティブ CUDA） |
| デバッグ | 難（trace + compile） | 易（Eager、行単位） |
| エコシステム | 研究寄り（Flax・Equinox） | 巨大（HF・torchvision など）|
| 採用 | ニッチ（Google/DeepMind/Anthropic） | 主流（どこでも） |
| 超大規模訓練 | 上（XLA・pmap・mesh）| 良（FSDP・DeepSpeed）|
| プロトタイピング | 遅め（関数型オーバーヘッド） | 速い（破壊的でサッと書ける） |
| 採用モデル | Gemini, Claude | LLaMA, GPT, Stable Diffusion |

**正直な結論**：特別な理由がなければ PyTorch。理由とは：TPU を使う、サンプルごとの勾配が必要、超大規模マルチデバイス訓練、または Google/DeepMind/Anthropic で働く——のいずれか。

---

# Build It — JAX + Optax で MNIST 訓練

## パラメータ初期化（クラスではなく関数）

```python
import jax
import jax.numpy as jnp
from jax import random
import optax

def init_params(key):
    k1, k2, k3 = random.split(key, 3)
    return {
        'layer1': {'w': jnp.sqrt(2.0/784) * random.normal(k1, (784, 256)),
                   'b': jnp.zeros(256)},
        'layer2': {'w': jnp.sqrt(2.0/256) * random.normal(k2, (256, 128)),
                   'b': jnp.zeros(128)},
        'layer3': {'w': jnp.sqrt(2.0/128) * random.normal(k3, (128, 10)),
                   'b': jnp.zeros(10)},
    }
```

He 初期化を手動で。**全重みが不変な配列、ネスト dict の葉**。

## 順伝播と損失（純粋関数）

```python
def forward(params, x):
    x = jnp.dot(x, params['layer1']['w']) + params['layer1']['b']
    x = jax.nn.relu(x)
    x = jnp.dot(x, params['layer2']['w']) + params['layer2']['b']
    x = jax.nn.relu(x)
    return jnp.dot(x, params['layer3']['w']) + params['layer3']['b']

def loss_fn(params, x, y):
    logits = forward(params, x)
    one_hot = jax.nn.one_hot(y, 10)
    return -jnp.mean(jnp.sum(jax.nn.log_softmax(logits) * one_hot, axis=-1))
```

`self` なし、保存状態なし。**params が入って、予測が出る**——それだけ。

## JIT コンパイル訓練ステップ

```python
@jax.jit
def train_step(params, opt_state, x, y):
    loss, grads = jax.value_and_grad(loss_fn)(params, x, y)
    updates, opt_state = optimizer.update(grads, opt_state, params)
    params = optax.apply_updates(params, updates)
    return params, opt_state, loss

@jax.jit
def accuracy(params, x, y):
    return jnp.mean(jnp.argmax(forward(params, x), axis=-1) == y)
```

`jax.value_and_grad` は損失と勾配を 1 度の trace で返す。`@jax.jit` で両関数を XLA にコンパイル。**最初の呼び出し以降、訓練ステップは Python を通らず動く**。

## 訓練ループ

```python
optimizer = optax.adam(learning_rate=1e-3)
key = random.PRNGKey(0)
params = init_params(key)
opt_state = optimizer.init(params)

for epoch in range(10):
    key, sub = random.split(key)
    perm = random.permutation(sub, len(X_train))
    Xs, ys = X_train[perm], y_train[perm]
    for i in range(len(X_train) // 128):
        xb = Xs[i*128:(i+1)*128]
        yb = ys[i*128:(i+1)*128]
        params, opt_state, loss = train_step(params, opt_state, xb, yb)

    test_acc = accuracy(params, X_test, y_test)
    print(f"Epoch {epoch+1}: test_acc={test_acc:.4f}")
```

10 エポックで ~97% テスト精度。エポック 1 は遅い（JIT コンパイル）、2 以降は高速。

**目に見えない要素**：`.zero_grad()` も `.backward()` も `.step()` もありません。すべてが 1 つの関数呼び出しに合成されている——勾配計算・Adam による変換・パラメータ適用、全部が `train_step` の中。

---

# Use It — エコシステム

JAX は基本要素のみ提供。便利ライブラリは別：

| ライブラリ | 役割 | スタイル |
|---|---|---|
| **Flax** (Google) | NN 層 | 明示的状態の `nn.Module` |
| **Equinox** (Patrick Kidger) | NN 層 | pytree ベース、Python らしい |
| **Optax** (DeepMind) | Optimizer + スケジュール | 合成可能な勾配変換 |
| **Orbax** (Google) | チェックポイント | pytree の保存/復元 |

## Flax — Google 標準

```python
import flax.linen as nn

class MLP(nn.Module):
    @nn.compact
    def __call__(self, x):
        x = nn.Dense(256)(x); x = nn.relu(x)
        x = nn.Dense(128)(x); x = nn.relu(x)
        return nn.Dense(10)(x)

model = MLP()
params = model.init(jax.random.PRNGKey(0), jnp.ones((1, 784)))    # params 作成
logits = model.apply(params, x_batch)                              # forward
```

PyTorch と同じ構造に見えるが、**`params` がモデルから分離**。`model` 自身は状態を持たない。

## Optax — 合成可能 Optimizer

```python
schedule = optax.warmup_cosine_decay_schedule(
    init_value=0.0, peak_value=1e-3, warmup_steps=1000, decay_steps=50000,
)

optimizer = optax.chain(
    optax.clip_by_global_norm(1.0),
    optax.adamw(learning_rate=schedule, weight_decay=0.01),
)
```

**勾配クリッピング・Warmup・重み減衰が `chain` で合成可能**。各 transform が勾配を順に変換していく——巨大なモノリシック optimizer クラスではなく、**小さな部品の組み合わせ**。

---

# AIとのつながり

| 概念 | どこで使われるか |
|---|---|
| jit + XLA | Gemini・Claude の訓練インフラ |
| vmap | サンプルごとの勾配、メタ学習、確率モデル |
| pmap / shard_map | TPU pod での超大規模並列訓練 |
| Pure functions | 再現性、テスト可能性、コンパイラ最適化の前提 |
| Pytree | パラメータ管理、勾配変換のすべての基盤 |
| Optax | DeepMind 公開コードの標準オプティマイザ |
| Flax / Equinox | LLM 研究プロジェクトの主要選択肢 |

---

# 演習

1. MLP に **Dropout** を追加。JAX では PRNG キーが必要——順伝播にキーを通し、各 Dropout 層で `split`。あり／なしでテスト精度を比較。
2. `jax.vmap` で 32 枚バッチの**サンプルごとの勾配**を計算。各サンプルの勾配ノルムを表示。最大勾配のサンプルは何か？
3. 手書き forward 関数を、任意層数で動く汎用 `mlp_forward(params, x)` に書き換え。`jax.tree.leaves` で層数を自動判定。
4. `@jax.jit` あり／なしで訓練ステップを 100 回ベンチマーク。あなたのハードウェアで何倍速い？ 初回のコンパイルオーバーヘッドは？
5. `optax.chain(optax.clip_by_global_norm(1.0), optax.adam(1e-3))` で**勾配クリッピング**を実装。あり／なしで勾配ノルムの推移をプロット。

---

# 用語集

| 用語 | よく言われる説明 | 本当の意味 |
|---|---|---|
| XLA | 「JAX を速くするやつ」 | Accelerated Linear Algebra——演算 fusion と GPU/TPU カーネル生成を行うコンパイラ |
| JIT | 「Just-in-time コンパイル」 | 初回呼び出しで trace、XLA に渡してコンパイル、以降はコンパイル済み版を実行 |
| 純粋関数 | 「副作用なし」 | 出力が入力のみで決まる。グローバル状態・破壊的変更・暗黙の乱数なし |
| vmap | 「自動バッチ化」 | 1 サンプル処理関数をバッチ処理関数に変換、書き直し不要 |
| pmap | 「自動並列化」 | 複数デバイスに関数を複製し入力バッチを分割 |
| Pytree | 「配列のネスト dict」 | list/tuple/dict/配列の任意のネスト。JAX が辿れる構造 |
| Tracing | 「計算を記録する」 | 抽象値で関数を実行して計算グラフを構築、実値は計算しない |
| 関数型 autograd | 「関数の grad」 | 微分を「関数の変換」として計算、テンソルに勾配を貼り付けない |
| Optax | 「JAX のオプティマイザ」 | Adam・SGD・クリップ・スケジュールを合成可能に並べた勾配変換ライブラリ |
| Flax | 「JAX の nn.Module」 | Google 製 JAX 用 NN ライブラリ。層抽象を加えつつ状態は明示的 |

---

# さらに学ぶ

- [JAX 公式ドキュメント](https://jax.readthedocs.io/) — grad・jit・vmap の優れたチュートリアル
- Bradbury et al. (2018): "JAX: composable transformations of Python+NumPy programs" — 設計哲学の論文
- [Flax 公式ドキュメント](https://flax.readthedocs.io/) — Google 製 NN ライブラリ
- Patrick Kidger (2021): "Equinox: neural networks in JAX via callable PyTrees" — Pythonic な代替
- [DeepMind Optax](https://github.com/google-deepmind/optax) — 標準オプティマイザライブラリ
- Colin Raffel (2020): "You Don't Know JAX" — 落とし穴とパターンの実用ガイド（T5 著者のひとり）
