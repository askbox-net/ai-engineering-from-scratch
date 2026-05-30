---
title: "ハイパーパラメータ調整"
subtitle: "ハイパーパラメータは学習開始前に回すつまみ。うまく回すことが、凡庸なモデルと優れたモデルの差になる"
author: "AI Engineering from Scratch — Phase 2 / Lesson 12"
lang: ja
---

# はじめに — 組み合わせ爆発

勾配ブースティングモデルには学習率・木の数・最大深さ・葉あたり最小サンプル・サブサンプル比・列サンプル比がある。6つのハイパーパラメータです。
各々に妥当な値が5個あれば、グリッドは $5^6 = 15{,}625$ 通り。各学習に10秒なら、全部試すのに43時間の計算です。

グリッドサーチは明白な方法ですが、スケールすると最悪です。ランダムサーチはより少ない計算で良い結果を出し、
ベイズ最適化は過去の評価から学んでさらに良くなります。**どの戦略を使うか、どのハイパーパラメータが実際に重要かを知ることが、無駄な GPU 時間を何日も節約します。**

ゴールは次の4つです。

- グリッドサーチ・ランダムサーチ・ベイズ最適化をゼロから実装し、サンプル効率を比較する
- ほとんどのハイパーパラメータが低実効次元のとき、なぜランダムサーチがグリッドを上回るか説明する
- サロゲートモデルと獲得関数を使うベイズ最適化ループを作る
- 適切な交差検証で検証セットへの過学習を避ける調整戦略を設計する

---

# 1. パラメータ vs ハイパーパラメータ

**パラメータ**は学習中に学ばれる（重み・バイアス・分割しきい値）。**ハイパーパラメータ**は学習開始前に設定し、学習のしかたを制御します。

| ハイパーパラメータ | 制御するもの | 典型範囲 |
|---|---|---|
| 学習率 | 1更新の歩幅 | 0.001〜1.0 |
| 木/エポック数 | 学習の長さ | 10〜10,000 |
| 最大深さ | モデル複雑度 | 1〜30 |
| 正則化 $\lambda$ | 過学習防止 | 0.0001〜100 |
| ドロップアウト率 | 無効化するニューロン割合 | 0.0〜0.5 |

---

# 2. グリッドサーチ vs ランダムサーチ

**グリッドサーチ**は指定値の全組み合わせを評価。網羅的だがハイパラ数に対し指数的にスケールします。
根本的な欠陥：1つのハイパラが重要で他が無関係なら、ほとんどの評価が無駄になります。

**ランダムサーチ**は分布からサンプリング。同じ9評価で、各ハイパラの9個の異なる値が得られます。

```{=latex}
\begin{center}
\begin{tikzpicture}[scale=0.85, font=\scriptsize]
  % --- グリッドサーチ ---
  \begin{scope}
    \draw (0,0) rectangle (2.4,2.4);
    \foreach \x in {0.4,1.2,2.0}
      \foreach \y in {0.4,1.2,2.0}
        \filldraw[blue!70] (\x,\y) circle (1.6pt);
    % 上の周辺分布（重要パラメータ: 3値のみ）
    \foreach \x in {0.4,1.2,2.0}
      \draw[blue!70] (\x,2.55) -- (\x,2.85);
    \node at (1.2,-0.4) {グリッド: 重要軸で3値のみ};
  \end{scope}
  % --- ランダムサーチ ---
  \begin{scope}[xshift=4cm]
    \draw (0,0) rectangle (2.4,2.4);
    \foreach \x/\y in {0.3/0.5,0.7/1.9,1.1/0.9,1.5/2.1,1.9/1.3,2.1/0.3,0.5/1.4,1.3/1.6,1.8/0.7}
      \filldraw[red!70] (\x,\y) circle (1.6pt);
    \foreach \x in {0.3,0.7,1.1,1.5,1.9,2.1,0.5,1.3,1.8}
      \draw[red!70] (\x,2.55) -- (\x,2.85);
    \node at (1.2,-0.4) {ランダム: 重要軸で9値};
  \end{scope}
\end{tikzpicture}
\end{center}
```

**ランダムがグリッドに勝つ理由（Bergstra & Bengio, 2012）**：
ほとんどのハイパラは低実効次元（6個中1-2個だけが重要）。グリッドは無関係な次元に評価を浪費し、
ランダムは重要次元を同じ予算でより密にカバーします。60試行で、最適の5%以内の点を95%の確率で見つけられます。

---

# 3. ベイズ最適化

ランダムサーチは結果を無視します。ベイズ最適化は**過去の評価から次にどこを探すか決めます**。
2つの要素：

- **サロゲートモデル**：高価な目的関数を近似する安価なモデル（通常ガウス過程）。任意の点で予測と不確かさを与える。
- **獲得関数**：活用（既知の良い点の近く）と探索（不確かさの高い所）のバランスで次の評価点を決める。
  期待改善（EI）・上側信頼限界（UCB）・改善確率（PI）など。

```
1. 探索空間を定義 → 初期ランダム点を評価
2. サロゲートを結果に当てる
3. 獲得関数で次の点を選ぶ → 評価
4. 予算が尽きるまで 2-3 を繰り返す
```

ベイズ最適化は、ランダムサーチより2-5倍少ない評価でより良いハイパラを見つけます。サロゲート当てはめの overhead は実モデル学習に比べ無視できます。

**早期停止と Hyperband**：明らかに悪い設定は10エポックで止めて次へ。
Hyperband は81設定を1エポックずつ始め、上位1/3を残して予算を3倍に……を繰り返し、良い設定を10-50倍速く見つけます。

---

# 4. ハイパラ重要度と実用戦略

| 重要度 | ハイパーパラメータ |
|---|---|
| 高 | 学習率（最初に調整）、推定器/エポック数（早期停止で代替）、正則化強度 |
| 中 | 最大深さ/層数、葉あたり最小サンプル、サブサンプル比 |
| 低 | 最大特徴数、活性化関数の選択、バッチサイズ（妥当範囲内） |

**実用ワークフロー**：(1) ライブラリのデフォルトから（しばしば8割方正しい）、(2) 粗いランダムサーチ（広範囲・20-50試行・早期停止）、
(3) 結果を分析し空間を狭める、(4) 細かい探索（ベイズ・50-100試行）、(5) 最良ハイパラで全訓練データに再学習。

**実用のコツ**：学習率と正則化は**対数一様**で探索（0.001と0.01の差は0.1と1.0の差と同じくらい重要）。
推定器数は調整せず早期停止で。予算の60%を上位2つのハイパラに。

## ネスト交差検証

単一の検証分割で調整すると、その fold に過学習するリスクがあります。**ネスト CV** は2ループで解決：
外ループ（評価）が train+val と test に分け不偏な性能を報告、内ループ（調整）が train+val を分け最良ハイパラを見つけます。

---

# Build It — 自分の手で作る

## グリッド・ランダムサーチ

```python
import itertools, numpy as np

def grid_search(objective, param_grid):
    best, best_score = None, -float("inf")
    for combo in itertools.product(*param_grid.values()):
        params = dict(zip(param_grid.keys(), combo))
        score = objective(params)
        if score > best_score:
            best_score, best = score, params
    return best, best_score

def random_search(objective, param_dist, n_iter=50, seed=42):
    rng = np.random.RandomState(seed)
    best, best_score = None, -float("inf")
    for _ in range(n_iter):
        params = {}
        for k, (kind, lo, hi) in param_dist.items():
            if kind == "log_float":
                params[k] = 10 ** rng.uniform(np.log10(lo), np.log10(hi))  # 対数一様
            elif kind == "int":
                params[k] = rng.randint(lo, hi + 1)
            else:
                params[k] = rng.uniform(lo, hi)
        score = objective(params)
        if score > best_score:
            best_score, best = score, params
    return best, best_score
```

## ベイズ最適化（ガウス過程＋期待改善）

```python
def rbf_kernel(A, B, ls=1.0):
    d = np.sum((A[:, None, :] - B[None, :, :]) ** 2, axis=2)
    return np.exp(-0.5 * d / ls**2)

def gp_predict(X_obs, y_obs, X_new):
    ym = y_obs.mean()
    K = rbf_kernel(X_obs, X_obs) + 1e-4 * np.eye(len(X_obs))
    L = np.linalg.cholesky(K)
    alpha = np.linalg.solve(L.T, np.linalg.solve(L, y_obs - ym))
    Ks = rbf_kernel(X_new, X_obs)
    mu = Ks @ alpha + ym                              # 予測
    v = np.linalg.solve(L, Ks.T)
    var = np.maximum(1.0 - np.sum(v**2, axis=0), 1e-6)  # 不確かさ
    return mu, var

def expected_improvement(mu, var, best_y):
    from math import erf
    sigma = np.sqrt(var)
    z = (mu - best_y) / (sigma + 1e-10)
    cdf = 0.5 * (1 + np.vectorize(lambda t: erf(t/np.sqrt(2)))(z))
    pdf = np.exp(-z**2/2) / np.sqrt(2*np.pi)
    return sigma * (z * cdf + pdf)                     # 活用と探索のバランス
```

GP サロゲートは各候補点で予測 $\mu$ と不確かさ $\text{var}$ を与え、期待改善が両者を釣り合わせます。
序盤は不確かさが高く探索、後半は有望領域に集中します。

---

# Use It — Optuna / scikit-learn

```python
import optuna

def objective(trial):
    lr = trial.suggest_float("lr", 1e-4, 1e-1, log=True)      # 対数スケール
    depth = trial.suggest_int("max_depth", 2, 10)
    n_est = trial.suggest_int("n_estimators", 50, 500)
    # model = GradientBoostingRegressor(learning_rate=lr, max_depth=depth, n_estimators=n_est)
    # return mean_squared_error(y_val, model.fit(X_train, y_train).predict(X_val))
    return (lr - 0.05)**2 + (depth - 5)**2            # ダミー目的

study = optuna.create_study(direction="minimize")
study.optimize(objective, n_trials=100)
print(study.best_params)
```

Optuna は枝刈り（MedianPruner で悪い試行を早期停止、40-60%計算節約）・分散探索・可視化を備えます。
sklearn の `RandomizedSearchCV`（`loguniform`/`randint` と組み合わせ）も手軽です。

**よくあるミス**：前処理によるデータリーク（必ず Pipeline 内で fold ごとに fit）、検証セットへの過学習（ネスト CV や別テストセット）、
探索範囲が狭すぎる（最良値が境界なら広げる）、相互作用無視（学習率と推定器数は一緒に調整）。

---

# AIとのつながり

| 概念 | どこで使われるか |
|---|---|
| グリッド/ランダムサーチ | 小規模調整、ベースライン |
| ベイズ最適化 | 高価なモデルの効率的調整、AutoML |
| Hyperband | 大規模調整、ニューラルアーキテクチャ探索 |
| 学習率スケジューラ | 深層学習の収束 |
| ネスト CV | 不偏な性能報告、論文 |
| 早期停止 | 計算節約、過学習防止 |

---

# 演習

1. グリッドとランダムを同じ予算（50評価）で比較。10回異なるシードで実行し、ランダムが勝つ頻度を見よ。
2. Hyperband をゼロから実装（81設定を1エポック、上位1/3を残し予算3倍）。総計算量を全設定フル実行と比較せよ。
3. 勾配ブースティングにコサインアニーリング学習率スケジューラを足し、固定学習率と比較せよ。
4. Optuna で RandomForest を実データに調整し、`plot_param_importances` でどのハイパラが効くか見よ。
5. 期待改善を実装し、探索 vs 活用を可視化（サロゲートの平均・不確かさと、EI が次に選ぶ点をプロット）。

---

# 用語集

| 用語 | よく言われる説明 | 本当の意味 |
|---|---|---|
| ハイパーパラメータ | 「選ぶ設定」 | 学習前に設定し学習過程を制御する値。データから学ばれない |
| グリッドサーチ | 「全組み合わせを試す」 | 指定グリッドの網羅探索。指数的コスト |
| ランダムサーチ | 「ランダムにサンプリング」 | 分布からサンプリング。重要次元をグリッドより良くカバー |
| ベイズ最適化 | 「賢い探索」 | サロゲートモデルで次の評価点を決め、探索と活用を釣り合わせる |
| サロゲートモデル | 「安価な近似」 | 高価な目的関数を観測から近似（通常ガウス過程） |
| 獲得関数 | 「次にどこを見るか」 | 期待改善と不確かさを釣り合わせて候補点を採点。EI・UCB |
| 早期停止 | 「時間の無駄を止める」 | 検証性能が改善しなくなったら学習を打ち切る |
| Hyperband | 「設定のトーナメント」 | 多設定を小予算で始め、良いものに予算を増やす適応的割当 |
| 学習率スケジューラ | 「学習中に lr を変える」 | 収束改善のため学習率を学習過程で調整 |

---

# さらに学ぶ

- [Bergstra & Bengio (2012): Random Search for Hyper-Parameter Optimization](https://jmlr.org/papers/v13/bergstra12a.html) — ランダムがグリッドに勝つことを示した論文
- [Snoek et al. (2012): Practical Bayesian Optimization](https://arxiv.org/abs/1206.2944) — ML へのベイズ最適化
- [Li et al. (2018): Hyperband](https://jmlr.org/papers/v18/16-558.html) — Hyperband 論文
- [Optuna: A Next-generation Hyperparameter Optimization Framework](https://arxiv.org/abs/1907.10902) — Optuna 論文
