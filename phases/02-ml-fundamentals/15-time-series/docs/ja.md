---
title: "時系列の基礎"
subtitle: "過去のパフォーマンスは未来の結果を予測する——先に定常性をチェックすれば"
author: "AI Engineering from Scratch — Phase 2 / Lesson 15"
lang: ja
---

# はじめに — 時系列は標準 ML の前提を壊す

時間順に並んだデータがあります。日次売上、時間ごとの気温、CPU 使用率、週次株価。次の値、次の週、次の四半期を予測したい。

標準 ML のツールキット（ランダム train/test 分割、交差検証、特徴行列入力→予測出力）に手を伸ばすと、**すべてのステップが間違いです**。

時系列は標準 ML の前提を壊します。サンプルは独立でない（今日の気温は昨日に依存）、ランダム分割は未来の情報を過去にリークさせる、
バックテストで良く見えた特徴が本番で失敗——時間で変化するパターンに依存しているから。

ランダム交差検証で95%精度のモデルが、適切な時間ベース評価では55%——この差は技術的なものではなく、
**紙の上で動くモデルと本番で動くモデルの差**です。

ゴールは次の4つです。

- 時系列を傾向・季節性・残差に分解し、定常性を検定する
- ラグ特徴と移動統計量で時系列を教師あり学習問題に変換する
- 未来情報のリークを防ぐウォークフォワード検証を実装する
- ランダム train/test 分割がなぜ時系列で無効か、適切な時間分割との性能差を示す

---

# 1. 何が時系列を違わせるか

標準 ML は **i.i.d.**（独立同分布）を仮定します。時系列はこれを破ります：

- **独立でない**：今日の株価は昨日に依存
- **同分布でない**：分布が時間とともに変化（12月の売上と3月は違う）

標準 ML ではサンプルは互換で、シャッフルしても何も変わりません。時系列では順序がすべて——**シャッフルは信号を破壊します**。

---

# 2. 時系列の構成要素と定常性

すべての時系列は3要素の組み合わせ：

- **傾向（trend）**：長期方向（売上が年10%成長）
- **季節性（seasonality）**：固定間隔の繰り返し（12月の小売スパイク）
- **残差（residual）**：傾向と季節性を除いた後の残り。白色雑音なら分解は信号を捉えた

**定常性**：統計的性質（平均・分散・自己相関）が時間で変わらない。多くの予測手法はこれを仮定します。

**チェック**：窓ごとの移動平均と標準偏差を計算。それらが漂うなら非定常。
**修正：差分化**。生の値の代わりに連続値の差をモデル化：$\text{diff}[t] = y[t] - y[t-1]$。
1回で定常にならなければ2回（2次差分）。実用では2回で十分です。

例：$[100, 102, 106, 112, 120]$（2次傾向）→ 1次差分 $[2, 4, 6, 8]$（1次傾向）→ 2次差分 $[2, 2, 2]$（定常）。

**自己相関関数（ACF）**は時刻 $t$ と $t-k$ の相関を $k$ について示します。
何ステップ前まで覚えているか、季節性があるか、いくつのラグ特徴を作るべきかを教えます。

---

# 3. ラグ特徴 — 時系列を教師あり学習へ

標準 ML モデルは特徴行列 $X$ と目的 $y$ を要求します。時系列は1列の値。橋渡しが**ラグ特徴**です。

系列 $[10, 12, 14, 13, 15]$ から lag-1, lag-2 特徴を作ります：

| lag_2 | lag_1 | target |
|---|---|---|
| 10 | 12 | 14 |
| 12 | 14 | 13 |
| 14 | 13 | 15 |

これで標準回帰問題になります。任意の ML モデル（線形回帰・ランダムフォレスト・勾配ブースティング）が予測できます。

**追加特徴**：移動統計量（平均・標準偏差・min/max）、カレンダー特徴（曜日・月・祝日）、差分値、累積統計量、比率特徴。

**ラグ数**：ACF で決める。ACF が10で意味あるなら少なくとも10ラグ、週次季節性なら lag 7（と 14）を含める。

**目的アライメントの罠**：目的は時刻 $t$ の値、全特徴は $t-1$ 以前の値でなければなりません。
誤って $t$ の値を特徴に含めると完璧な予測——そして全く使えないモデルになります。最もよくある時系列のバグです。

---

# 4. ウォークフォワード検証 — 最重要

これが本レッスンで最重要の概念です。標準 k-fold はサンプルをランダムに train/test に割り当てます。
時系列ではこれが**未来情報をリーク**させます。

```{=latex}
\begin{center}
\begin{tikzpicture}[scale=1.0, font=\scriptsize]
  \draw[->, gray!60] (-0.2,0) -- (8.3,0) node[right]{時間};
  \foreach \i in {1,...,4} {
    \pgfmathsetmacro\y{4 - \i + 1}                  % 上から下へ
    \pgfmathsetmacro\trainEnd{1.5 + 1.2*\i}          % 訓練の右端
    \pgfmathsetmacro\testEnd{\trainEnd + 1.2}
    \node at (-1.1,\y) {fold \i};
    \filldraw[blue!50] (0,\y-0.18) rectangle (\trainEnd,\y+0.18);   % 訓練
    \filldraw[red!60]  (\trainEnd,\y-0.18) rectangle (\testEnd,\y+0.18);  % 検証
  }
  \node[blue!60!black, font=\tiny] at (1.5,4.55) {訓練（過去）};
  \node[red!60!black, font=\tiny]  at (6.5,4.55) {検証（未来）};
  \node[font=\tiny, gray] at (3.7,-0.5) {各 fold で訓練が検証より時間的に前 → 未来情報のリークなし};
\end{tikzpicture}
\end{center}
```

各テスト fold には全訓練データより後のデータしか含まれず、未来リークなし——デプロイ後の性能の正直な推定が得られます。

**拡張窓（expanding）**は全履歴を訓練に使う（窓が拡大）。**スライド窓（sliding）**は固定サイズで前進。
古いデータが今も有用なら expanding、世界が変わるなら sliding。

---

# 5. ARIMA・手法選択・よくあるミス

**ARIMA(p, d, q)**：AR（過去 $p$ 値）＋ I（$d$ 回差分化）＋ MA（過去 $q$ 個の誤差）。ACF/PACF か auto-ARIMA で選びます。

| 手法 | 得意 | 季節性 | 外部特徴 |
|---|---|---|---|
| ラグ特徴 + ML | 多くの外部特徴を持つ表データ | カレンダー特徴で | ○ |
| ARIMA | 単一の単変量系列、短期 | SARIMA で | × |
| 指数平滑 | 単純な傾向+季節性 | Holt-Winters | × |
| Prophet | 業務予測、祝日 | フーリエ項で | 限定的 |
| ニューラルネット（LSTM, Transformer） | 長系列、多系列 | 学習 | ○ |

実用上、**ラグ特徴＋勾配ブースティングが最強の出発点**です。

**よくあるミス**：ランダム train/test 分割、未来特徴の混入、季節性への過学習、スケール変化の無視、ラグ過多、差分化なし。

---

# Build It — 自分の手で作る

## ラグ特徴とウォークフォワード分割

```python
import numpy as np

def make_lag_features(series, n_lags):
    n = len(series)
    X = np.full((n, n_lags), np.nan)
    for lag in range(1, n_lags + 1):
        X[lag:, lag - 1] = series[:-lag]              # y[t-lag] を特徴 lag-1 に
    valid = ~np.isnan(X).any(axis=1)
    return X[valid], series[valid]                    # 最初の n_lags 行を捨てる

def walk_forward_split(n, n_splits=5, min_train=50):
    step = max(1, (n - min_train) // n_splits)
    for i in range(n_splits):
        train_end = min_train + i * step
        test_end = min(train_end + step, n)
        if train_end >= n: break
        yield slice(0, train_end), slice(train_end, test_end)   # train が test より前
```

## 単純 AR モデルと定常性チェック

```python
class SimpleAR:
    def __init__(self, n_lags=5):
        self.n_lags = n_lags

    def fit(self, series):
        X, y = make_lag_features(series, self.n_lags)
        X_b = np.column_stack([np.ones(len(X)), X])
        theta = np.linalg.lstsq(X_b, y, rcond=None)[0]
        self.bias, self.weights = theta[0], theta[1:]
        return self

    def predict(self, lags):                          # 直近の n_lags 個から1ステップ予測
        return self.bias + np.dot(self.weights, lags)

def autocorrelation(series, max_lag=20):
    n, mean, var = len(series), series.mean(), series.var()
    return np.array([np.mean((series[:n-k]-mean) * (series[k:]-mean)) / var
                     for k in range(max_lag + 1)])

# 定常性: 前半と後半の平均/分散が大きく違えば非定常
def is_stationary(series):
    half = len(series) // 2
    m1, m2 = series[:half].mean(), series[half:].mean()
    v1, v2 = series[:half].var(), series[half:].var()
    return abs(m1 - m2) < 0.5 * np.sqrt(v1) and 0.5 < v2/v1 < 2
```

ACF が大きく出るラグを特徴に選び、定常でなければ差分化してから当てます。

---

# Use It — scikit-learn / statsmodels

```python
from sklearn.model_selection import TimeSeriesSplit
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error

X, y = make_lag_features(series, n_lags=10)
tscv = TimeSeriesSplit(n_splits=5)                    # 時間順の交差検証
for tr, te in tscv.split(X):
    m = GradientBoostingRegressor().fit(X[tr], y[tr])
    print(mean_absolute_error(y[te], m.predict(X[te])))

# ARIMA は statsmodels
# from statsmodels.tsa.arima.model import ARIMA
# ARIMA(train_series, order=(5,1,2)).fit().forecast(steps=30)
```

**必ず勝つべきベースライン**：(1) **永続性**（明日=今日）、(2) **季節ナイーブ**（今日=先週同日）、(3) 移動平均。
凝ったモデルが季節ナイーブに負けたらバグ（未来リーク・誤った評価・本当に予測不能）。

**評価指標**：MAE（直感的）、RMSE（大誤差を強く罰する）、MAPE（スケール独立だが0で未定義）。

---

# AIとのつながり

| 概念 | どこで使われるか |
|---|---|
| ラグ特徴 + ML | 需要予測、売上予測、在庫管理 |
| ウォークフォワード検証 | あらゆる時系列の評価 |
| 定常性・差分化 | ARIMA、金融時系列 |
| ACF/PACF | ラグ選択、季節性検出 |
| LSTM / Transformer | 多変量・長系列予測 |
| 季節ナイーブ | 必須のベースライン |

---

# 演習

1. 線形傾向のある系列を生成し、移動統計量で定常性をチェック。差分化を適用して再チェック。2次傾向では差分化が何回必要か。
2. 周期7の季節系列で ACF を計算。最大相関のラグを使い、連続ラグでなくそれだけで特徴を作る。精度はどう変わるか。
3. Ridge 回帰をラグ特徴で学習し、ランダム 80/20 分割とウォークフォワードで評価を比較。ランダム分割は性能をどれだけ過大評価するか。
4. 移動平均（窓7）・移動標準偏差・曜日特徴をラグ特徴に追加。あり/なしで精度を比較せよ。
5. 5ステップ先を予測する。再帰戦略（予測を次の入力に）と直接戦略（各ホライズン別モデル）を比較。

---

# 用語集

| 用語 | よく言われる説明 | 本当の意味 |
|---|---|---|
| 定常性 | 「統計が時間で変わらない」 | 平均・分散・自己相関が時間不変 |
| 差分化 | 「連続値を引く」 | $y[t]-y[t-1]$ で傾向を除く |
| 自己相関（ACF） | 「自分との相関」 | 系列と遅延版の相関、ラグの関数 |
| 偏自己相関（PACF） | 「直接相関のみ」 | より短いラグの効果を除いた相関 |
| ラグ特徴 | 「過去値を入力に」 | $y[t-1],\dots,y[t-k]$ で $y[t]$ を予測 |
| ウォークフォワード検証 | 「時間を尊重する CV」 | 訓練が常にテストより時間的に前 |
| ARIMA | 「古典時系列モデル」 | AR + 差分化 + MA |
| 季節性 | 「カレンダーの繰り返し」 | 周期的・予測可能なサイクル |
| 傾向 | 「長期方向」 | 系列水準の持続的増減 |
| 拡張窓 | 「全履歴を使う」 | 訓練窓が fold ごとに拡大 |
| スライド窓 | 「固定履歴」 | 訓練窓が固定長で前進 |

---

# さらに学ぶ

- [Hyndman & Athanasopoulos: Forecasting: Principles and Practice (3rd ed.)](https://otexts.com/fpp3/) — 時系列予測の最良の無料教科書
- [scikit-learn TimeSeriesSplit](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TimeSeriesSplit.html) — sklearn のウォークフォワード分割
- [statsmodels ARIMA](https://www.statsmodels.org/stable/generated/statsmodels.tsa.arima.model.ARIMA.html) — 診断つき ARIMA 実装
- [Makridakis et al. (2022): The M5 Competition](https://www.sciencedirect.com/science/article/pii/S0169207021001874) — 大規模予測競技、ML vs 統計手法
