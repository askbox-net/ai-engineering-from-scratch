---
title: "フーリエ変換"
subtitle: "すべての信号は正弦波の和である。フーリエ変換は、どの正弦波かを教えてくれる"
author: "AI Engineering from Scratch — Phase 1 / Lesson 20"
lang: ja
---

# はじめに — 時間領域は周波数を隠す

音声は時間に沿った圧力の列、株価は日々の値の列、画像は空間上のピクセル強度の格子——
すべて**時間領域（または空間領域）**のデータです。値がある添字に沿って変化します。

しかし多くのパターンは時間領域では見えません。この音は純音か和音か？この株価に週次サイクルはあるか？
これらは**周波数成分**の問いで、時間領域はそれを隠します。

**フーリエ変換は、データを時間領域から周波数領域へ変換します。** 信号を異なる周波数の正弦波に分解し、
各々の振幅（強さ）と位相（始まり）を教えます。

ML で重要な理由：CNN の畳み込みは周波数領域の乗算、Transformer の位置エンコーディングは周波数分解、
音声モデル（音声認識・音楽生成）はスペクトログラム上で動き、時系列モデルは周期パターンを探します。

ゴールは次の4つです。

- DFT をゼロから実装し、$O(N\log N)$ の Cooley-Tukey FFT と照合する
- 周波数係数を解釈する：振幅・位相・パワースペクトルを抽出する
- 畳み込み定理を使い、FFT 乗算で畳み込みを行う
- フーリエ周波数分解を Transformer の位置エンコーディングと CNN の畳み込み層に結びつける

---

# 1. DFT の定義 — 時間から周波数へ

$N$ サンプル $x[0], \dots, x[N-1]$ から $N$ 個の周波数係数を作ります。

$$
X[k] = \sum_{n=0}^{N-1} x[n]\, e^{-2\pi i k n / N}
$$

各 $X[k]$ は複素数。大きさ $|X[k]|$ が周波数 k の振幅、偏角が位相オフセットです。
鍵は $e^{-2\pi i k n/N}$ が周波数 k の回転フェイザーであること——
DFT は信号と N 個の等間隔周波数との相関を計算します。信号がその周波数のエネルギーを持てば相関は大きく、なければ0に近い。

たとえば「周波数3と7の正弦波の和」は、時間領域では複雑な波形ですが、周波数領域では**2本のスパイク**になります。

```{=latex}
\begin{center}
\begin{tikzpicture}[>=Stealth, scale=0.9]
  % 左: 時間領域（2正弦波の和）
  \begin{scope}
    \draw[->, gray!60] (-0.3,0) -- (4,0) node[right, font=\scriptsize]{時間};
    \draw[->, gray!60] (0,-1.3) -- (0,1.5) node[above, font=\scriptsize]{振幅};
    \draw[thick, blue, domain=0:3.6, samples=120]
      plot (\x, {0.7*sin(deg(3*\x)) + 0.35*sin(deg(7*\x))});
    \node[font=\scriptsize] at (1.8,-1.6) {時間領域の信号};
  \end{scope}
  % 矢印
  \draw[->, very thick] (4.4,0.2) -- (5.4,0.2) node[midway, above, font=\scriptsize]{DFT};
  % 右: 周波数領域（2スパイク）
  \begin{scope}[xshift=6cm]
    \draw[->, gray!60] (-0.3,0) -- (3.6,0) node[right, font=\scriptsize]{周波数};
    \draw[->, gray!60] (0,-0.3) -- (0,1.5) node[above, font=\scriptsize]{パワー};
    \draw[very thick, red] (1.2,0) -- (1.2,1.2);
    \draw[very thick, red] (2.4,0) -- (2.4,0.6);
    \node[red, font=\scriptsize] at (1.2,-0.3) {3};
    \node[red, font=\scriptsize] at (2.4,-0.3) {7};
    \node[font=\scriptsize] at (1.8,-1.6) {周波数スペクトル};
  \end{scope}
\end{tikzpicture}
\end{center}
```

---

# 2. 各係数の意味と逆DFT

- **$X[0]$（DC 成分）**：全サンプルの和＝平均に比例。定数（ゼロ周波数）オフセット。
- **$1 \le k \le N/2$（正の周波数）**：k は N サンプルあたりのサイクル数。k が大きいほど高周波。
- **$X[N/2]$（ナイキスト周波数）**：N サンプルで表せる最高周波数。これを超えるとエイリアシング。
- **$N/2 < k < N$（負の周波数）**：実信号では $X[N-k] = \overline{X[k]}$。有用な情報は最初の $N/2+1$ 個に。

**逆DFT**は周波数係数から信号を完全復元します（指数の符号を正に、$1/N$ で正規化）。

$$
x[n] = \frac{1}{N}\sum_{k=0}^{N-1} X[k]\, e^{2\pi i k n / N}
$$

情報は失われません。DFT は**基底変換**——同じ情報を別の座標系で表すだけです。

---

# 3. FFT — 高速化

定義どおりの DFT は $O(N^2)$。$N=10^6$ なら $10^{12}$ 演算。
**FFT** は同じ結果を $O(N\log N)$ で計算します（$N=10^6$ なら約2000万演算）。

Cooley-Tukey は分割統治です。

```
1. 信号を偶数添字・奇数添字に分ける
2. 各半分の DFT を再帰的に計算
3. ツイドル因子 e^{-2πik/N} で2つを結合
```

$$
X[k] = E[k] + e^{-2\pi i k/N}\, O[k], \qquad
X[k + N/2] = E[k] - e^{-2\pi i k/N}\, O[k]
$$

各再帰レベルが $O(N)$、レベルが $\log_2 N$ 個——合計 $O(N\log N)$。
FFT は信号長が2のべき乗である必要があり、実務では次の2のべき乗までゼロパディングします。

---

# 4. 畳み込み定理 — CNN への鍵

信号処理で最も重要な結果の1つで、CNN に直結します。

**時間領域の畳み込みは、周波数領域の要素ごとの乗算に等しい。**

$$
x * h = \mathrm{IFFT}\bigl(\mathrm{FFT}(x) \odot \mathrm{FFT}(h)\bigr)
$$

直接畳み込みは $O(NM)$、FFT ベースは $O(N\log N)$。大きなカーネルでは劇的に速い。
これが大きな受容野を持つ畳み込み層で起きていることです。
（DFT は循環畳み込みを計算するので、線形畳み込みには両信号を $N+M-1$ までゼロパディングします。）

FNet のように、注意機構を丸ごと FFT に置き換え、$O(N^2)$ でなく $O(N\log N)$ で競争力ある精度を出すアーキテクチャもあります。

---

# 5. スペクトル解析・窓関数・性質

- **パワースペクトル** $|X[k]|^2$：各周波数のエネルギー。**位相スペクトル** $\arg(X[k])$：位相オフセット。
- **周波数分解能**：$\Delta f = f_s/N$、ビン k の周波数 $f_k = k f_s/N$、最大 $f_s/2$（ナイキスト）。
- **窓関数**：DFT は信号を周期的とみなすため、端が不連続だと**スペクトル漏れ**が生じます。
  Hann/Hamming 窓で端を0にテーパーして漏れを減らします。

| 性質 | 時間領域 | 周波数領域 |
|---|---|---|
| 線形性 | $ax + by$ | $aX + bY$ |
| 時間シフト | $x[n-k]$ | $X[f]e^{-2\pi i f k/N}$ |
| 畳み込み | $x * h$ | $X \odot H$（要素ごと） |
| パーセバル | $\sum|x[n]|^2$ | $\frac{1}{N}\sum|X[k]|^2$ |
| 共役対称（実入力） | $x[n]$ 実 | $X[k] = \overline{X[N-k]}$ |

パーセバルの定理：エネルギーは両領域で保存されます。

---

# 6. ML への接続

## 位置エンコーディング

元の Transformer の正弦波位置エンコーディングは、各次元ペアが異なる周波数で振動します。
周波数は高（次元0,1）から低（最終次元）へ幾何的に並び、各位置に全周波数帯にわたる固有パターンを与えます——
フーリエ係数が信号を一意に識別するのと同様です。**相対位置**が線形関数で表せるのも利点です。

## CNN とスペクトログラム

畳み込み層は畳み込み定理により FFT 乗算と等価。小さな $3\times3$ カーネルは直接畳み込みが速いが、
大きなカーネルや大域畳み込みでは FFT が大幅に速い。

**スペクトログラム**：単一の FFT は信号全体の周波数を教えますが、いつ起きたかは分かりません。
**短時間フーリエ変換（STFT）**は重なる窓ごとに FFT を計算し、時間×周波数の2D 表現を作ります。
音声認識モデル（Whisper など）は**メルスペクトログラム**（人間の音高知覚に合わせた周波数軸）を入力にします。

## エイリアシング

ナイキスト $f_s/2$ を超える周波数は、低い周波数に化けます。90Hz を 100Hz でサンプルすると 10Hz に見え、
サンプルだけからは区別できません。だから AD 変換器はサンプリング前に反エイリアシングフィルタを掛けます。
ML では、適切な低域通過なしの特徴マップのダウンサンプリングでエイリアシングが現れます。

---

# Build It — 自分の手で作る

## DFT・逆DFT・FFT（Cooley-Tukey）

```python
import math

class Complex:
    def __init__(self, real, imag=0.0): self.real, self.imag = real, imag
    def __add__(self, o): return Complex(self.real+o.real, self.imag+o.imag)
    def __sub__(self, o): return Complex(self.real-o.real, self.imag-o.imag)
    def __mul__(self, o):
        return Complex(self.real*o.real - self.imag*o.imag,
                       self.real*o.imag + self.imag*o.real)

def _w(angle): return Complex(math.cos(angle), math.sin(angle))

def dft(x):                                        # O(N^2)
    N = len(x); out = []
    for k in range(N):
        total = Complex(0, 0)
        for n in range(N):
            xn = x[n] if isinstance(x[n], Complex) else Complex(x[n])
            total = total + xn * _w(-2*math.pi*k*n/N)
        out.append(total)
    return out

def fft(x):                                        # O(N log N), N は2のべき乗
    N = len(x)
    if N <= 1:
        return [x[0] if isinstance(x[0], Complex) else Complex(x[0])]
    even = fft(x[0::2])
    odd  = fft(x[1::2])
    out = [Complex(0)] * N
    for k in range(N // 2):
        t = _w(-2*math.pi*k/N) * odd[k]            # ツイドル因子
        out[k]          = even[k] + t
        out[k + N//2]   = even[k] - t
    return out
```

## パワースペクトルと FFT 畳み込み

```python
def power_spectrum(X):
    return [xk.real**2 + xk.imag**2 for xk in X]

# 純音の周波数を特定
signal = [math.sin(2*math.pi*3*n/32) for n in range(32)]
X = fft(signal)
power = power_spectrum(X)
peak = max(range(1, 16), key=lambda k: power[k])
print("ピーク周波数:", peak)                       # 3
```

DFT → IDFT で元信号が機械精度で復元され、FFT は DFT と $10^{-10}$ 以内で一致します。

---

# Use It — NumPy / SciPy

```python
import numpy as np

signal = np.sin(2*np.pi*5*np.arange(256)/256)
spectrum = np.fft.fft(signal)                      # 最適化された C 実装
freqs = np.fft.fftfreq(256, d=1/256)
power = np.abs(spectrum) ** 2                       # パワースペクトル

from scipy.signal import windows, fftconvolve, stft
windowed = signal * windows.hann(256)              # 窓掛け（漏れ低減）
y = fftconvolve(signal, [0.25, 0.5, 0.25], mode='same')   # FFT 畳み込み
f, t, Zxx = stft(signal, nperseg=64)               # スペクトログラム
```

スペクトログラム行列は (周波数, 時間枠) の形。各列が1時間窓のパワースペクトル——音声 ML モデルの入力です。

---

# AIとのつながり

| 概念 | どこで使われるか |
|---|---|
| DFT / FFT | スペクトル解析、音声処理 |
| 畳み込み定理 | CNN、大カーネルの高速畳み込み |
| スペクトログラム / STFT | 音声認識（Whisper のメルスペクトログラム） |
| 位置エンコーディング | Transformer、FNet |
| パーセバル / パワースペクトル | エネルギー保存、信号解析 |
| エイリアシング | ダウンサンプリング、反エイリアシングプーリング |

---

# 演習

1. 未知周波数（1〜50Hz）の正弦波を 128Hz で1秒サンプルし、DFT で周波数を特定。ノイズを加えるとスペクトルはどう変わるか。
2. 長さ64のランダム信号で DFT と FFT を計算し全係数が一致することを確かめ、256/512/1024/2048 で計時せよ。
3. $x=[1,2,3,4,0,0,0,0]$、$h=[1,1,1,0,0,0,0,0]$ の循環畳み込みを直接と FFT 経由で計算し一致を確かめよ。
4. 10Hz と 12Hz（近接）の和を 128Hz でサンプルし、窓なし・Hann・Hamming のパワースペクトルを比較。どれが2ピークを分離しやすいか。
5. $d_{\text{model}}=128$ の正弦波位置エンコーディングを作り、2位置の内積が $|p_1-p_2|$ だけに依存することを示せ。

---

# 用語集

| 用語 | 意味 |
|---|---|
| DFT | N 時間サンプルを N 周波数係数に変換。各係数はその周波数の複素正弦波との相関 |
| FFT | DFT を $O(N\log N)$ で計算。Cooley-Tukey は偶奇を再帰分割 |
| 逆DFT | 周波数係数から時間信号を復元。符号反転＋$1/N$ |
| 周波数ビン | 出力の各添字 k は周波数 $k f_s/N$ Hz を表す |
| DC 成分 | $X[0]$、ゼロ周波数係数。信号平均に比例 |
| ナイキスト周波数 | $f_s/2$、表せる最高周波数。超えるとエイリアス |
| パワースペクトル | $|X[k]|^2$。周波数ごとのエネルギー分布 |
| スペクトル漏れ | 非周期信号を周期とみなすことで生じる偽の周波数。窓で低減 |
| ツイドル因子 | FFT バタフライで部分 DFT を結合する $e^{-2\pi i k/N}$ |
| 畳み込み定理 | 時間領域の畳み込み＝周波数領域の要素積。CNN の基礎 |
| パーセバルの定理 | エネルギーがフーリエ変換で保存される |
| エイリアシング | ナイキストを超える周波数が低周波に化ける |

---

# さらに学ぶ

- [Cooley & Tukey (1965): FFT 原論文](https://www.ams.org/journals/mcom/1965-19-090/S0025-5718-1965-0178586-1/) — 計算を変えた論文
- [3Blue1Brown: But what is the Fourier Transform?](https://www.youtube.com/watch?v=spUNpyF58BY) — 最良の視覚的入門
- [Lee-Thorp et al.: FNet (2021)](https://arxiv.org/abs/2105.03824) — 自己注意を FFT に置き換える
- [The Scientist and Engineer's Guide to DSP](http://www.dspguide.com/) — FFT・窓・スペクトル解析の無料教科書
- [Radford et al.: Whisper (2022)](https://arxiv.org/abs/2212.04356) — メルスペクトログラムを入力にする音声認識
