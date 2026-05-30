---
title: "数値的安定性"
subtitle: "浮動小数点は漏れのある抽象。学習中に必ず噛みついてくる。しかも予兆なく"
author: "AI Engineering from Scratch — Phase 1 / Lesson 13"
lang: ja
---

# はじめに — 突然 NaN になる学習

モデルが3時間学習し、突然損失が NaN になる。print を足す。
ステップ9000ではロジットは正常。9001では `inf`。9002では全勾配が `nan` になり、学習は死ぬ。

あるいは——学習は完走したのに、論文より精度が2%低い。
アーキテクチャもハイパラもデータも一致。違いは、論文は float32、あなたは適切なスケーリングなしの float16 を使ったこと。
32ビット分の累積丸め誤差が、静かに精度を食ったのです。

**数値的安定性は理論的な心配事ではありません。** 成功する学習と、静かに失敗する学習の差です。
あなたがデバッグする本格的な ML バグは、最終的にすべて浮動小数点に行き着きます。

ゴールは次の4つです。

- 最大値引きトリックで数値的に安定な softmax と log-sum-exp を実装する
- 浮動小数点のオーバーフロー・アンダーフロー・桁落ちを見抜く
- 中心差分で解析的勾配を数値的勾配と照合する
- 学習で float16 より bfloat16 が好まれる理由と、損失スケーリングが勾配アンダーフローを防ぐ仕組みを説明する

---

# 1. IEEE 754 — 実数の格納形式

コンピュータは実数を IEEE 754 規格の浮動小数点で格納します。**符号ビット・指数部・仮数部**の3つからなります。

$$
\text{値} = (-1)^{\text{符号}} \times 2^{\text{指数}-127} \times 1.\text{仮数}
$$

**仮数部が精度（有効桁数）**を、**指数部が範囲（表せる大小）**を決めます。

```{=latex}
\begin{center}
\begin{tikzpicture}[scale=1.0, font=\scriptsize]
  % float32
  \node[left] at (0,1.2) {float32};
  \fill[gray!50]  (0,1.0) rectangle (0.3,1.4);  \node at (0.15,1.2) {S};
  \fill[blue!30]  (0.3,1.0) rectangle (2.3,1.4); \node at (1.3,1.2) {指数 8};
  \fill[red!25]   (2.3,1.0) rectangle (8.05,1.4);\node at (5.2,1.2) {仮数 23};
  \draw (0,1.0) rectangle (8.05,1.4);
  % bfloat16
  \node[left] at (0,0.4) {bfloat16};
  \fill[gray!50]  (0,0.2) rectangle (0.3,0.6);   \node at (0.15,0.4) {S};
  \fill[blue!30]  (0.3,0.2) rectangle (2.3,0.6);  \node at (1.3,0.4) {指数 8};
  \fill[red!25]   (2.3,0.2) rectangle (4.05,0.6); \node at (3.15,0.4) {仮数 7};
  \draw (0,0.2) rectangle (4.05,0.6);
  % float16
  \node[left] at (0,-0.4) {float16};
  \fill[gray!50]  (0,-0.6) rectangle (0.3,-0.2);  \node at (0.15,-0.4) {S};
  \fill[blue!30]  (0.3,-0.6) rectangle (1.55,-0.2);\node at (0.92,-0.4) {指数 5};
  \fill[red!25]   (1.55,-0.6) rectangle (4.05,-0.2);\node at (2.8,-0.4) {仮数 10};
  \draw (0,-0.6) rectangle (4.05,-0.2);
\end{tikzpicture}
\end{center}
```

| 形式 | ビット | 指数 | 仮数 | 十進桁 | 範囲（約） |
|---|---|---|---|---|---|
| float64 | 64 | 11 | 52 | 〜15-16 | $\pm 1.8\times10^{308}$ |
| float32 | 32 | 8 | 23 | 〜7-8 | $\pm 3.4\times10^{38}$ |
| float16 | 16 | 5 | 10 | 〜3-4 | $\pm 65{,}504$ |
| bfloat16 | 16 | 8 | 7 | 〜2-3 | $\pm 3.4\times10^{38}$ |

float16 が表せる最大は $65{,}504$——ロジット・勾配・活性が日常的に超える、危険なほど小さい値です。
bfloat16 は float32 と同じ8ビット指数（同じ範囲）を持ちつつ仮数を削ったもの。
**学習では精度より範囲が効く**ので、bfloat16 が勝ちます。

---

# 2. なぜ 0.1 + 0.2 ≠ 0.3 か

$0.1$ は2進で循環小数（$0.000110011\ldots$）になり、正確に表せません。
float32 は仮数23ビットに丸めるので、$0.1 + 0.2 = 0.30000000000000004$ になります。

これが ML で効く理由：(1) `if loss < threshold` が誤判定する、
(2) 数千ステップの勾配更新の累積が真の和からずれる、(3) 再現性テストが `==` で失敗する。

**修正**：浮動小数点を `==` で比較しない。`abs(a - b) < epsilon` か `math.isclose()` を使う。

---

# 3. 桁落ち（catastrophic cancellation）

ほぼ等しい2つの浮動小数点を引くと、有効桁が打ち消し合い、丸め誤差が先頭桁に昇格します。

$$
\underbrace{1.0000001}_{\text{float32で } 1.00000011920929} - 1.0000000
= 0.00000011920929 \quad (\text{真値 } 0.0000001,\ \text{相対誤差 19\%})
$$

ML では、大きな平均を持つデータの分散 $\mathbb{E}[x^2]-\mathbb{E}[x]^2$、ほぼ等しい対数確率の差、
小さすぎる $h$ の有限差分で起こります。**修正**：大きくてほぼ等しい数の引き算を避けるよう式を組み替える
（分散は Welford 法、対数確率は終始 log 空間で）。

---

# 4. オーバーフロー・アンダーフローと log-sum-exp トリック

`exp()` は ML で最大のオーバーフロー源です。

$$
\exp(88.7) \approx 3.4\times10^{38}\ (\text{float32 の限界}), \qquad
\exp(89) = \infty,\qquad
\exp(-104) = 0
$$

`log(sum(exp(x_i)))` を素直に計算すると危険です。大きい $x_i$ で $\exp$ が発散し、
すべて非常に負だと全項がアンダーフローして $\log(0)=-\infty$。**最大値を引く**トリックで解決します。

$$
\log\sum_i e^{x_i} = c + \log\sum_i e^{x_i - c}, \qquad c = \max_i x_i
$$

導出は単純で、$e^{x_i} = e^{x_i - c}\cdot e^c$ を和の外に括り出すだけ。
$c = \max(x)$ とすれば最大の指数が $e^0 = 1$ になり、オーバーフローは不可能。
和は少なくとも1なので $\log$ がアンダーフローもしません。

---

# 5. なぜ softmax に最大値引きが必要か

$$
\mathrm{softmax}(x_i) = \frac{e^{x_i}}{\sum_j e^{x_j}}
$$

ロジット $[100, 101, 102]$ は素朴計算だと $e^{100}=\infty$（float32）でオーバーフロー。
最大値 $102$ を引くと $[e^{-2}, e^{-1}, e^0] = [0.135, 0.368, 1.0]$ となり、結果は同一・計算は安全。
**これは最適化ではなく、正しさの要件**です。

---

# 6. NaN と Inf の検出・予防

`nan` と `inf` は計算をウイルスのように伝播します。1つの `nan` 勾配が重みを `nan` にし、
以降すべての出力が `nan`。学習は1ステップで死にます。

- `inf` の発生源：大きな正数の `exp`、ゼロ除算、累積のオーバーフロー
- `nan` の発生源：$0/0$、$\infty-\infty$、$\infty\times0$、負数の `sqrt`/`log`、既存 `nan` を含む演算

**予防**：(1) `exp` の入力をクランプ `exp(clamp(x, -80, 80))`、(2) 分母に $\epsilon$ を足す `x/(y+10^{-8})`、
(3) `log` の中に $\epsilon$、(4) 安定実装（log-sum-exp）を使う、(5) 勾配クリッピング、(6) デバッグ時は順伝播ごとに `nan`/`inf` を確認。

---

# 7. 数値的勾配チェック

逆伝播の解析的勾配にはバグがありえます。有限差分で検証します（**中心差分**は $O(h^2)$ 精度）。

$$
\frac{df}{dx} \approx \frac{f(x+h) - f(x-h)}{2h}, \qquad h = 10^{-5} \sim 10^{-7}
$$

$$
\text{相対誤差} = \frac{|g_{\text{解析}} - g_{\text{数値}}|}{\max(|g_{\text{解析}}|, |g_{\text{数値}}|, 10^{-8})}
$$

目安：$<10^{-7}$ 完璧、$<10^{-5}$ 許容、$>10^{-3}$ どこかおかしい。
新しい層・損失を実装したら必ずチェック（PyTorch なら `torch.autograd.gradcheck()`）。

---

# 8. 混合精度学習と bfloat16

GPU の Tensor Core は float16 行列積を float32 より 2〜8倍速く計算します。**混合精度学習**はこれを使います：
float32 のマスター重みを保ち、順伝播・逆伝播は float16（高速）、損失は float32（オーバーフロー防止）。

問題は、勾配が非常に小さい（$10^{-8}$ 以下）と float16 がゼロにアンダーフローし、学習が止まること。
**損失スケーリング**で解決します。

$$
\text{損失} \times 1024 \to \text{勾配が1024倍（アンダーフロー閾値の上へ）} \to \text{更新前に} \div 1024
$$

動的損失スケーリングは倍率を自動調整します（オーバーフローしたら半分、$N$ ステップ無事なら倍）。

## bfloat16 が学習で勝つ理由

float16 は精度が高い（仮数10ビット）が範囲が狭い（最大 $65{,}504$）。
bfloat16 は精度が低い（仮数7）が範囲は float32 と同じ。学習中のスパイクで活性は $65{,}504$ を超え、
float16 はオーバーフロー、bfloat16 は耐えます。損失スケーリングも bfloat16 では通常不要。
だから TPU や A100/H100 は bfloat16 を native サポートします。

---

# 9. 勾配クリッピングと正規化層

**勾配爆発**は、多層を通して勾配が指数的に増大する現象（RNN・深い網・Transformer で頻出）。

- **値でクリップ**：各要素を $[-v, v]$ にクランプ。単純だが勾配の向きを変えうる。
- **ノルムでクリップ**（標準）：$\lVert g\rVert > \tau$ なら $g \leftarrow g\cdot\tau/\lVert g\rVert$。向きを保つ。

典型値：Transformer は $\tau=1.0$、RL は $0.5$、単純な網は $5.0$。

**正規化層**（BatchNorm/LayerNorm/RMSNorm）は正則化だけでなく**数値安定化器**でもあります。
正規化なしでは活性が層を通して指数的に増大しえます。

$$
\mathrm{LayerNorm}(x) = \frac{x - \mathrm{mean}(x)}{\mathrm{std}(x) + \epsilon}\cdot\gamma + \beta
$$

$\epsilon$（通常 $10^{-5}$）が全活性が同一のときのゼロ除算を防ぎます。各層で値を安全な範囲に保ちます。

---

# 10. よくある ML 数値バグ

| 症状 | 原因 | 修正 |
|---|---|---|
| 数エポックで損失 NaN | ロジット増大で softmax オーバーフロー、学習率過大 | 安定 softmax、学習率↓、勾配クリッピング |
| 損失が $\log(\text{クラス数})$ で停滞 | ほぼ一様な出力、勾配消失 | ラベル確認、損失確認、死んだ ReLU 確認 |
| 検証精度が 1-3% 低い | 損失スケーリングなしの混合精度 | 動的損失スケーリング or bfloat16 |
| 一部の層で勾配ノルム 0 | 死んだ ReLU、float16 アンダーフロー | LeakyReLU/GELU、勾配スケーリング |
| `exp` が損失で `inf` | 最大値引きなしの生ロジット | `log_softmax` を使う |

---

# Build It — 安定な実装

## 素朴 vs 安定な softmax と log-sum-exp

```python
import math

def softmax_stable(logits):
    m = max(logits)                              # 最大値を引く
    exps = [math.exp(z - m) for z in logits]
    return [e / sum(exps) for e in exps]

def logsumexp_stable(values):
    c = max(values)
    return c + math.log(sum(math.exp(v - c) for v in values))

print(softmax_stable([100.0, 101.0, 102.0]))    # 素朴版は [nan, nan, nan]
print(logsumexp_stable([500.0, 501.0, 502.0]))  # 素朴版は inf
```

## 安定な交差エントロピー

```python
def cross_entropy_stable(true_class, logits):
    m = max(logits)
    shifted = [z - m for z in logits]
    log_sum_exp = math.log(sum(math.exp(s) for s in shifted))
    return -(shifted[true_class] - log_sum_exp)   # log_softmax を直接計算

print(cross_entropy_stable(1, [2.0, 5.0, 1.0]))
```

## 勾配チェックとノルムクリッピング

```python
def numerical_gradient(f, x, h=1e-5):
    grad = []
    for i in range(len(x)):
        xp, xm = x[:], x[:]
        xp[i] += h; xm[i] -= h
        grad.append((f(xp) - f(xm)) / (2 * h))    # 中心差分
    return grad

def clip_by_norm(grads, max_norm):
    norm = math.sqrt(sum(g**2 for g in grads))
    if norm > max_norm:
        return [g * max_norm / norm for g in grads]  # 向きを保つ
    return grads

# 解析的勾配 [2x+3y, 3x+3y^2] を数値勾配と照合
f = lambda p: p[0]**2 + 3*p[0]*p[1] + p[1]**3
print(numerical_gradient(f, [2.0, 1.0]))           # ≈ [7.0, 9.0]
print(clip_by_norm([10.0, 20.0, 30.0], 5.0))       # ノルム5に縮小、向き不変
```

---

# AIとのつながり

| 概念 | どこで使われるか |
|---|---|
| 安定 softmax / log-sum-exp | 分類の損失、アテンション、系列モデル |
| 勾配チェック | 新しい層・損失のデバッグ |
| 混合精度 / 損失スケーリング | 大規模学習の高速化（AMP） |
| bfloat16 | TPU・最新 GPU での学習 |
| 勾配クリッピング | RNN・Transformer の学習安定化 |
| 正規化層 | 活性の暴走防止、収束改善 |

---

# 演習

1. **桁落ち。** $[10^6, 10^6{+}1, 10^6{+}2]$ の分散を $\mathbb{E}[x^2]-\mathbb{E}[x]^2$（float32）で計算し、Welford 法と比較せよ（真値 0.6667）。
2. **精度の限界。** `1.0 + x == 1.0` となる最小の正の float32 $x$（マシンイプシロン）を探し、`numpy.finfo(float32).eps` と一致を確かめよ。
3. **log-sum-exp の端ケース。** (a) 全値同じ、(b) 1つだけ非常に大、(c) 全値 $-1000$ で `logsumexp_stable` を検証せよ。
4. **層の勾配チェック。** 線形層 $y=Wx+b$ の解析的逆伝播を実装し、$3\times2$ 重みで `numerical_gradient` と照合せよ。
5. **損失スケーリング実験。** $[10^{-9}, 10^{-3}]$ の勾配を float16 化して0になる割合を測り、$\times1024$ してから測り直せ。

---

# 用語集

| 用語 | よく言われる説明 | 本当の意味 |
|---|---|---|
| IEEE 754 | 「浮動小数点の規格」 | 2進浮動小数点の形式・丸め・特殊値（inf, nan）を定める国際規格 |
| マシンイプシロン | 「精度の限界」 | $1.0 + e \neq 1.0$ となる最小の $e$。float32 で約 $1.19\times10^{-7}$ |
| 桁落ち | 「引き算での精度喪失」 | ほぼ等しい数を引くと有効桁が消え丸め誤差が支配する |
| オーバーフロー | 「数が大きすぎ」 | 最大表現値を超え inf になる。$\exp(89)$ は float32 でオーバーフロー |
| アンダーフロー | 「数が小さすぎ」 | 最小正数より0に近く 0.0 になる |
| log-sum-exp トリック | 「先に最大値を引く」 | $\log\sum e^x$ を安全に計算。softmax・交差エントロピーで使う |
| 混合精度 | 「順 float16・逆 float32」 | 速度重視は低精度、敏感な所は高精度。2-3倍速 |
| 損失スケーリング | 「勾配アンダーフロー防止」 | 損失を定数倍して勾配を float16 範囲に保ち、更新前に割り戻す |
| bfloat16 | 「Brain float」 | 指数8（float32 と同じ範囲）・仮数7。学習向け |
| 勾配クリッピング | 「勾配ノルムを上限に」 | 勾配ベクトルをノルム閾値に縮小。爆発を防ぐ |

---

# さらに学ぶ

- [What Every Computer Scientist Should Know About Floating-Point (Goldberg)](https://docs.oracle.com/cd/E19957-01/806-3568/ncg_goldberg.html) — 決定版のリファレンス
- [Mixed Precision Training (Micikevicius et al., 2018)](https://arxiv.org/abs/1710.03740) — 損失スケーリングを導入した NVIDIA 論文
- [AMP: Automatic Mixed Precision (PyTorch)](https://pytorch.org/docs/stable/amp.html) — 実践ガイド
- [Kahan Summation (Wikipedia)](https://en.wikipedia.org/wiki/Kahan_summation_algorithm) — 丸め誤差を抑える和のアルゴリズム
