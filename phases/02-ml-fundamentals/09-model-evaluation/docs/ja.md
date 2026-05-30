---
title: "モデル評価"
subtitle: "モデルは、それを測る方法の良し悪し以上には良くならない"
author: "AI Engineering from Scratch — Phase 2 / Lesson 09"
lang: ja
---

# はじめに — 95%精度は良いのか

モデルを学習した。データで95%精度。良い？

かもしれないし、そうでないかもしれません。データの95%が1クラスなら、常にそのクラスを予測するモデルが95%精度を取りますが、完全に無用です。
学習に使ったのと同じデータで評価したなら、95%は意味がありません（答えを暗記しただけ）。
時間成分のあるデータをランダムシャッフルして分割したなら、未来のデータで過去を予測しているかもしれません。

**モデル評価は ML プロジェクトが最も失敗する場所**です。誤った指標は悪いモデルを良く見せ、誤った分割はモデルにカンニングを許し、誤った比較は悪いモデルを選ばせます。
評価を正しくすることは、本番で動くモデルと、実データを見た瞬間に壊れるモデルの違いです。

ゴールは次の4つです。

- K-fold・層化 K-fold 交差検証をゼロから実装し、不均衡データで層化が重要な理由を説明する
- 適合率・再現率・F1・AUC-ROC と回帰指標（MSE/RMSE/MAE/R²）をゼロから計算する
- 学習曲線を解釈し、モデルが高バイアスか高バリアンスかを診断する
- データリーク・誤った指標選択・テストセット汚染などのよくあるミスを特定する

---

# 1. train / validation / test

3つの分割、3つの目的：

- **訓練セット**：モデルが学ぶ。学習中にこれらの例を見る。
- **検証セット**：ハイパラ調整・モデル選択。学習はしないが、判断がこれに影響される。
- **テストセット**：最後に一度だけ触れ、最終性能を報告。テスト性能を見て戻ってモデルを変えたら、もはやテストセットではなく第2の検証セットです。

テストセットは、報告した性能が真に未知のデータでの性能を反映するという hold-out 保証です。

## K-fold 交差検証

小データでは単一分割はデータを無駄にし、ノイジーな推定を与えます。K-fold はすべてのデータを訓練と検証の両方に使います。
データを $K$ 個の等サイズ fold に分け、各 fold について $K-1$ 個で学習・残り1個で検証し、$K$ 個のスコアを平均します。
$K=5$ や $10$ が標準。**層化 K-fold** は各 fold のクラス分布を保ちます（不均衡データで重要——ランダム分割だと少数クラスが1 foldに偏りうる）。

---

# 2. 分類指標

**混同行列**が基礎です（TP/TN/FP/FN）。ここから全指標が導かれます。

$$
\text{精度} = \frac{TP+TN}{\text{全体}}, \quad
\text{適合率} = \frac{TP}{TP+FP}, \quad
\text{再現率} = \frac{TP}{TP+FN}, \quad
\text{F1} = \frac{2PR}{P+R}
$$

精度はクラス不均衡で誤解を招きます。適合率は偽陽性が高コストなとき、再現率は偽陰性が高コストなときに使います。

**AUC-ROC**：受信者操作特性曲線の下の面積。様々な分類しきい値で真陽性率（TPR）対偽陽性率（FPR）をプロットします。
$\text{AUC}=0.5$ はランダム、$1.0$ は完全分離。**しきい値に依存せず**、モデルが陽性を陰性より上位にランクする能力を測ります。

```{=latex}
\begin{center}
\begin{tikzpicture}[>=Stealth, scale=2.4, font=\scriptsize]
  \draw[->, gray!60] (0,0) -- (1.15,0) node[right]{FPR};
  \draw[->, gray!60] (0,0) -- (0,1.15) node[above]{TPR};
  \draw (0,0) rectangle (1,1);
  % ランダム（対角線）
  \draw[dashed, gray] (0,0) -- (1,1) node[midway, sloped, above, font=\tiny]{ランダム (AUC=0.5)};
  % ROC 曲線（上に膨らむ）
  \draw[thick, blue] (0,0) .. controls (0.05,0.55) and (0.25,0.9) .. (0.5,0.95)
    .. controls (0.75,0.99) and (0.9,1.0) .. (1,1);
  \node[blue] at (0.6,0.6) {ROC 曲線};
  \node[blue!60!black, font=\tiny] at (0.55,0.4) {AUC};
\end{tikzpicture}
\end{center}
```

---

# 3. 回帰指標と学習曲線

$$
\text{MSE} = \frac{1}{n}\sum(y-\hat y)^2, \quad
\text{RMSE} = \sqrt{\text{MSE}}, \quad
\text{MAE} = \frac{1}{n}\sum|y-\hat y|, \quad
R^2 = 1 - \frac{SS_{\text{res}}}{SS_{\text{tot}}}
$$

MSE は大誤差を二乗で罰し外れ値に敏感、MAE は線形で頑健、RMSE は目的変数と同じ単位、R² は説明分散の割合（1で完全、0で平均予測と同等、負で平均より悪い）。

**学習曲線**（訓練・検証スコアを訓練サイズの関数でプロット）：

- **高バイアス（未学習）**：両曲線が低スコアに収束。データを増やしても無駄。より複雑なモデルが必要。
- **高バリアンス（過学習）**：訓練スコアは高いが検証スコアが大きく低い。ギャップ大。データを増やすと改善する。

---

# 4. よくある評価ミス

| ミス | 内容 |
|---|---|
| データリーク | テストの情報が学習に漏れる（分割前に全データでスケーラーをfit、時系列で未来を含める）。必ず分割してから前処理 |
| クラス不均衡 | 99%正常なら常に「正常」で99%精度。適合率/再現率/F1/AUC を使う |
| 誤った指標 | 再現率が重要な医療診断で精度を最適化、外れ値の多いデータで MAE でなく RMSE |
| 層化分割の不使用 | 不均衡データで少数クラスが検証 fold にほとんど入らず不安定 |
| テストし過ぎ | テスト性能を見て調整するたびにテストセットに過学習。テストは1回限り |

---

# Build It — 自分の手で作る

## K-fold と層化 K-fold

```python
import random, math

def kfold_split(n, k=5, seed=42):
    random.seed(seed)
    idx = list(range(n)); random.shuffle(idx)
    fs = n // k
    folds = []
    for i in range(k):
        s = i*fs; e = s+fs if i < k-1 else n
        folds.append((idx[:s] + idx[e:], idx[s:e]))   # (train, val)
    return folds

def stratified_kfold(y, k=5, seed=42):
    random.seed(seed)
    by_class = {}
    for i, label in enumerate(y):
        by_class.setdefault(label, []).append(i)
    folds = [{"train": [], "val": []} for _ in range(k)]
    for label, idx in by_class.items():
        random.shuffle(idx)
        fs = len(idx) // k
        for i in range(k):
            s = i*fs; e = s+fs if i < k-1 else len(idx)
            folds[i]["val"] += idx[s:e]                # クラス比を各foldで保つ
            folds[i]["train"] += idx[:s] + idx[e:]
    return [(f["train"], f["val"]) for f in folds]
```

## 分類・回帰指標と ROC/AUC

```python
def confusion(y_true, y_pred):
    tp = sum(t==1 and p==1 for t, p in zip(y_true, y_pred))
    tn = sum(t==0 and p==0 for t, p in zip(y_true, y_pred))
    fp = sum(t==0 and p==1 for t, p in zip(y_true, y_pred))
    fn = sum(t==1 and p==0 for t, p in zip(y_true, y_pred))
    return tp, tn, fp, fn

def f1(y_true, y_pred):
    tp, tn, fp, fn = confusion(y_true, y_pred)
    p = tp/(tp+fp) if tp+fp else 0
    r = tp/(tp+fn) if tp+fn else 0
    return 2*p*r/(p+r) if p+r else 0

def auc_roc(y_true, scores):
    pts = []
    P, N = sum(y_true), len(y_true) - sum(y_true)
    for thr in sorted(set(scores), reverse=True):
        pred = [1 if s >= thr else 0 for s in scores]
        tp = sum(t==1 and p==1 for t, p in zip(y_true, pred))
        fp = sum(t==0 and p==1 for t, p in zip(y_true, pred))
        pts.append((fp/N if N else 0, tp/P if P else 0))   # (FPR, TPR)
    pts.sort()
    return sum((pts[i][0]-pts[i-1][0])*(pts[i][1]+pts[i-1][1])/2   # 台形則
               for i in range(1, len(pts)))

def r_squared(y_true, y_pred):
    ym = sum(y_true)/len(y_true)
    ss_res = sum((t-p)**2 for t, p in zip(y_true, y_pred))
    ss_tot = sum((t-ym)**2 for t in y_true)
    return 1 - ss_res/ss_tot if ss_tot else 0
```

---

# Use It — scikit-learn

```python
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import roc_auc_score, classification_report
from sklearn.linear_model import LogisticRegression

model = LogisticRegression()
scores = cross_val_score(model, X, y, cv=StratifiedKFold(5), scoring="f1")
print(scores.mean(), scores.std())
```

自作版は交差検証の中身（for ループとインデックス管理だけ）、各指標の計算（TP/FP/TN/FN を数えるだけ）、層化の重要性を正確に示します。

---

# AIとのつながり

| 概念 | どこで使われるか |
|---|---|
| train/val/test | あらゆるモデル開発の基礎 |
| K-fold / 層化 | 頑健な性能推定、不均衡データ |
| 適合率/再現率/F1/AUC | 分類評価、モデル比較 |
| MSE/MAE/R² | 回帰評価 |
| 学習曲線 | バイアス/バリアンスの診断（Lesson 10） |
| データリーク | 評価の落とし穴、本番との乖離 |

---

# 演習

1. 適合率-再現率曲線を実装し、平均適合率（PR 曲線下面積）を計算。不均衡データで ROC と比較し、どちらが有益か説明せよ。
2. ネスト交差検証（外ループで性能評価、内ループでハイパラ調整）を実装し、リークなしに2モデルを公平比較せよ。
3. モデル比較の置換検定（ラベルをシャッフルして再学習、100回で帰無分布を作り p 値を計算）を実装せよ。

---

# 用語集

| 用語 | よく言われる説明 | 本当の意味 |
|---|---|---|
| 過学習 | 「訓練データを暗記」 | 訓練のノイズを捉え、訓練では良いが未知データで悪い |
| 交差検証 | 「異なる部分集合でテスト」 | 検証に使う部分を体系的に回転させ、全回転で平均 |
| 適合率 | 「予測陽性のうち正しい割合」 | $TP/(TP+FP)$ |
| 再現率 | 「実際の陽性をどれだけ拾えたか」 | $TP/(TP+FN)$ |
| AUC-ROC | 「クラス分離の良さ」 | 全しきい値での TPR vs FPR 曲線下面積。0.5〜1.0 |
| R² | 「説明された分散の割合」 | $1 - SS_{\text{res}}/SS_{\text{tot}}$ |
| データリーク | 「モデルがカンニング」 | 予測時に得られない情報を学習に使い楽観的評価 |
| 学習曲線 | 「データ量で性能がどう変わるか」 | 訓練・検証スコア対訓練サイズ。未/過学習を明かす |
| 層化分割 | 「クラス比を保つ」 | 各部分集合が全体と同じクラス比を持つよう分割 |

---

# さらに学ぶ

- [scikit-learn モデル選択ガイド](https://scikit-learn.org/stable/model_selection.html) — 交差検証・指標・ハイパラ調整の包括リファレンス
- [Beyond Accuracy: Precision and Recall (Google ML)](https://developers.google.com/machine-learning/crash-course/classification/precision-and-recall) — インタラクティブな説明
- [A Survey of Cross-Validation Procedures (Arlot & Celisse, 2010)](https://projecteuclid.org/journals/statistics-surveys/volume-4/issue-none/A-survey-of-cross-validation-procedures-for-model-selection/10.1214/09-SS054.full) — CV 戦略の厳密な扱い
