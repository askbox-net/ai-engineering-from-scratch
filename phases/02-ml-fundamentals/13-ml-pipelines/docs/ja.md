---
title: "ML パイプライン"
subtitle: "モデルはプロダクトではない。パイプラインがプロダクトだ。生データからデプロイ済み予測まで、すべて再現可能でなければならない"
author: "AI Engineering from Scratch — Phase 2 / Lesson 13"
lang: ja
---

# はじめに — ノートブックから本番へ

ノートブックでデータを読み込み、欠損値を中央値で埋め、特徴をスケーリングし、モデルを学習して精度を表示。動作する。出荷する。

1ヶ月後、誰かが再学習すると別の結果が出ます。**中央値はテストデータを含む全データで計算された**（データリーク）。
スケーリングのパラメータが保存されておらず、推論で別の統計が使われる。特徴量エンジニアリングのコードが訓練と提供で
コピペされ、コピーが分岐した。新カテゴリが本番に現れ、エンコーダがクラッシュ。

これらは仮の話ではなく、**ML システムが本番で失敗する最も多い理由**です。
パイプラインはすべての変換を**1つの順序付き再現可能なオブジェクト**にまとめてこれを解決します。

ゴールは次の4つです。

- 補完・スケーリング・エンコーディング・モデル学習を1つの再現可能オブジェクトに連結する ML パイプラインを作る
- データリークのシナリオを特定し、パイプラインが訓練データだけにトランスフォーマを fit して防ぐ仕組みを説明する
- 数値特徴とカテゴリ特徴に異なる前処理を適用する ColumnTransformer を作る
- パイプラインのシリアル化を実装し、同じ fit 済みパイプラインが訓練と本番で同一結果を出すことを示す

---

# 1. パイプラインとは

パイプラインは**データ変換の順序付き列＋モデル**です。各ステップは前ステップの出力を入力にし、
全体を訓練データで一度 fit します。推論時は同じ fit 済みパイプラインが新データを変換し予測を出します。

```{=latex}
\begin{center}
\begin{tikzpicture}[>=Stealth, scale=0.92, font=\scriptsize,
  b/.style={draw, rounded corners, fill=blue!12, minimum height=6mm, inner sep=3pt},
  g/.style={draw, rounded corners, fill=green!14, minimum height=6mm, inner sep=3pt}]
  % fit 経路
  \node at (-1.1,1.0) {\textbf{fit}};
  \node[b] (x1) at (0.2,1.0) {$X_\text{train}$};
  \node[b] (s1) at (2.0,1.0) {Scaler.fit\_transform};
  \node[b] (e1) at (4.5,1.0) {Encoder.fit\_transform};
  \node[g] (m1) at (7.1,1.0) {Model.fit};
  \draw[->] (x1) -- (s1); \draw[->] (s1) -- (e1); \draw[->] (e1) -- (m1);
  % predict 経路
  \node at (-1.1,0.0) {\textbf{predict}};
  \node[b] (x2) at (0.2,0.0) {$X_\text{test}$};
  \node[b, fill=blue!6] (s2) at (2.0,0.0) {Scaler.transform};
  \node[b, fill=blue!6] (e2) at (4.5,0.0) {Encoder.transform};
  \node[g, fill=green!6] (m2) at (7.1,0.0) {Model.predict};
  \draw[->] (x2) -- (s2); \draw[->] (s2) -- (e2); \draw[->] (e2) -- (m2);
  \node[font=\tiny, gray] at (3.7,-0.7) {テスト時は transform のみ（fit しない）→ リーク防止};
\end{tikzpicture}
\end{center}
```

パイプラインが保証すること：(1) 変換は訓練データのみで fit される（リークなし）、(2) 同じ変換が推論で適用される、
(3) オブジェクト全体をシリアル化して1つの成果物としてデプロイできる、(4) 交差検証が fold ごとにパイプラインを適用し、微妙なリークを防ぐ。

---

# 2. データリーク — 沈黙の殺し屋

データリークはテストや未来の情報が訓練に混入することです。

**リーク（誤）**：

```python
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)                # ← 全データで fit（テストも含む）
X_train, X_test = X_scaled[:800], X_scaled[800:]
```

スケーラーがテストデータを見ています。平均と標準偏差にテストサンプルが入り、精度推定が膨らみます。

**正しい**：

```python
X_train, X_test = X[:800], X[800:]
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)            # 訓練のみで fit
X_test  = scaler.transform(X_test)                 # テストは transform のみ
```

パイプラインを使えばこれを意識する必要がありません。**自動で正しく処理されます。**

---

# 3. sklearn Pipeline と ColumnTransformer

sklearn の `Pipeline` がトランスフォーマとエスティメータを連結します。

```python
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LogisticRegression()),
])
pipe.fit(X_train, y_train)                          # 内部で順に fit_transform → fit
predictions = pipe.predict(X_test)                  # 内部で順に transform → predict
```

実データには数値とカテゴリの列があり、異なる前処理が必要です。`ColumnTransformer` がこれを扱います。

```python
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer

numeric_pipe = Pipeline([
    ("impute", SimpleImputer(strategy="median")),
    ("scale", StandardScaler()),
])
categorical_pipe = Pipeline([
    ("impute", SimpleImputer(strategy="most_frequent")),
    ("encode", OneHotEncoder(handle_unknown="ignore")),   # 本番では必須: 未知カテゴリで0ベクトル
])
preprocessor = ColumnTransformer([
    ("num", numeric_pipe, ["age", "income"]),
    ("cat", categorical_pipe, ["city", "plan"]),
])
full = Pipeline([("preprocess", preprocessor), ("model", GradientBoostingClassifier())])
```

`handle_unknown="ignore"` は本番で重要——モデルが見たことのない新カテゴリでクラッシュせず、ゼロベクトルを返します。

---

# 4. 実験追跡・バージョニング・再現性

パイプラインで学習は再現可能になりますが、**実験全体の追跡**（どのハイパラ・データ・コードでどの指標になったか）も必要です。

**MLflow**：パラメータ・指標・アーティファクト・モデルを記録。

```python
import mlflow

with mlflow.start_run():
    mlflow.log_params({"max_depth": 5, "n_estimators": 100})
    pipe.fit(X_train, y_train)
    mlflow.log_metric("accuracy", pipe.score(X_test, y_test))
    mlflow.sklearn.log_model(pipe, "model")          # モデル全体を保存
```

**モデルレジストリ**でバージョン・ステージ（Staging/Production/Archived）を管理し、即座にロールバックできます。

**データバージョニング（DVC）**：コードは git で管理、データは git で扱えません。
DVC が大きなデータをリモート（S3 など）に保存し、ハッシュだけを git に置きます——**git コミットがコードとデータの両方をピン留め**します。

**再現性に必要な4要素**：(1) 乱数シード固定（numpy/random/torch）、(2) 依存関係ピン留め（requirements.txt）、(3) データバージョニング、(4) ハイパラを設定ファイルに（ハードコードしない）。

---

# 5. よくあるパイプラインのミス

| ミス | なぜ問題か | 修正 |
|---|---|---|
| 分割前に全データで fit | データリーク | `Pipeline` ＋ `cross_val_score` を使う |
| 特徴量エンジニアリングがパイプライン外 | 訓練と提供で別の変換 | 全変換を Pipeline に入れる |
| 未知カテゴリを処理しない | 本番で新値でクラッシュ | `OneHotEncoder(handle_unknown="ignore")` |
| 列名をハードコード | スキーマ変更で壊れる | 設定から列名リストを読む |
| データ検証なし | 不正データで黙って誤予測 | 予測前にスキーマチェック |
| 訓練/提供のスキュー | 本番で違う特徴を見る | 訓練と提供で同一の Pipeline オブジェクト |

---

# Build It — Pipeline をゼロから

```python
import numpy as np

class StandardScalerScratch:
    def fit(self, X):
        self.mean = X.mean(axis=0)
        self.std = np.where(X.std(axis=0) == 0, 1.0, X.std(axis=0))
        return self
    def transform(self, X):       return (X - self.mean) / self.std
    def fit_transform(self, X):   return self.fit(X).transform(X)

class Pipeline:
    def __init__(self, steps):    self.steps = steps   # [(name, transformer), ..., (name, model)]

    def fit(self, X, y):
        Xc = X.copy()
        for _, step in self.steps[:-1]:               # トランスフォーマは fit_transform
            Xc = step.fit_transform(Xc)
        self.steps[-1][1].fit(Xc, y)                  # 最終ステップは model.fit
        return self

    def predict(self, X):
        Xc = X.copy()
        for _, step in self.steps[:-1]:               # テスト時は transform のみ（fit しない）
            Xc = step.transform(Xc)
        return self.steps[-1][1].predict(Xc)

# シリアル化で本番と訓練の一致を保証
import joblib
# joblib.dump(pipe, "model.pkl"); loaded = joblib.load("model.pkl")
```

鍵は `predict` で `fit_transform` を呼ばないこと——テスト時は学習済みパラメータで `transform` するだけです。
これで訓練/提供スキューが自動的に防げます。

---

# Use It — scikit-learn

```python
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_val_score

# cross_val_score がパイプラインを fold ごとに正しく扱う（リークなし）
scores = cross_val_score(full, X, y, cv=5, scoring="accuracy")
print(scores.mean(), scores.std())

# 保存・読み込み・本番デプロイ
import joblib
joblib.dump(full, "pipeline.pkl")
loaded = joblib.load("pipeline.pkl")
predictions = loaded.predict(new_data)
```

---

# AIとのつながり

| 概念 | どこで使われるか |
|---|---|
| Pipeline | あらゆる本番 ML、訓練/提供の一貫性 |
| ColumnTransformer | 混合型データの前処理 |
| MLflow / wandb | 実験追跡、モデルレジストリ |
| DVC | データバージョニング、再現性 |
| データリーク防止 | 公平な評価、本番性能の信頼性 |

---

# 演習

1. 数値3列＋カテゴリ2列のデータセットで Pipeline を作り、`ColumnTransformer` で中央値補完＋スケーリング、最頻値補完＋OneHotEncoding を適用、5分割 CV で学習せよ。
2. 意図的にデータリーク（分割前に全データで scaler を fit）を起こし、リーク版とパイプライン版の CV スコアを比較。差はどれくらいか。
3. `joblib.dump` でシリアル化し、別スクリプトで読み込み予測。予測が同一であることを確かめよ。
4. 上位2数値列に多項式特徴（次数2）を作るカスタムトランスフォーマを Pipeline に追加。どこに置くべきか。
5. MLflow で異なるハイパラで5回実験を走らせ、`mlflow ui` で比較し最良モデルを選べ。

---

# 用語集

| 用語 | よく言われる説明 | 本当の意味 |
|---|---|---|
| パイプライン | 「変換とモデルの連鎖」 | fit 済みトランスフォーマとモデルの順序付き列。リーク防止のため1単位として適用 |
| データリーク | 「テスト情報が訓練に漏れた」 | 訓練セット外の情報をモデル構築に使い、性能推定が膨らむ |
| ColumnTransformer | 「列ごとに異なる前処理」 | 列の部分集合に異なるパイプラインを適用し結果を結合 |
| 実験追跡 | 「実行を記録」 | パラメータ・指標・成果物・コードバージョンを学習ごとに記録 |
| MLflow | 「追跡＆デプロイ」 | 実験追跡・モデルレジストリ・デプロイのオープンソースプラットフォーム |
| DVC | 「データの git」 | 大データのバージョン管理。git にハッシュ、リモートに実体 |
| モデルレジストリ | 「モデルのバージョンカタログ」 | ステージラベル（staging/production）でモデルを管理 |
| 訓練/提供スキュー | 「ノートでは動いたのに」 | 訓練と推論でデータ処理が違い、黙ってエラーを起こす |
| 再現性 | 「同じコード、同じ結果」 | 同じコード・データ・設定から同一結果を得られる性質 |

---

# さらに学ぶ

- [scikit-learn Pipeline ドキュメント](https://scikit-learn.org/stable/modules/compose.html) — 公式リファレンス
- [MLflow ドキュメント](https://mlflow.org/docs/latest/index.html) — 実験追跡とモデルレジストリ
- [DVC ドキュメント](https://dvc.org/doc) — データバージョニング
- [Sculley et al. (2015): Hidden Technical Debt in ML Systems](https://papers.nips.cc/paper/2015/hash/86df7dcfd896fcaf2674f757a2463eba-Abstract.html) — ML システムの複雑性に関する古典論文
- [Google: Rules of ML](https://developers.google.com/machine-learning/guides/rules-of-ml) — 実践的な本番 ML のルール
