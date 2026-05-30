---
title: "ニューラルネットのデバッグ"
subtitle: "コードはコンパイルされ、実行され、数値が出力される。その数値は間違っていて、何もクラッシュしない——エラーメッセージのないデバッグへようこそ"
author: "AI Engineering from Scratch — Phase 3 / Lesson 13"
lang: ja
---

# はじめに — 「サイレントなバグ」の世界

普通のソフトウェアは壊れるとクラッシュします。Null ポインタ参照は例外を投げる。型ミスマッチはコンパイル時に失敗する。Off-by-one エラーは明らかに違う結果を出す。

**ニューラルネットはその親切を与えてくれません**。

壊れたニューラルネットは**完走し、損失値を出力し、予測を返します**。損失は下がっているように見えるかもしれない。予測も「それっぽく」見えるかもしれない。
しかしモデルは静かに間違っている——ショートカットを学び、ノイズを暗記し、無意味な局所最小値に収束している。Google の研究者は、ML デバッグの **60〜70% の時間は「サイレントなバグ」**——エラーは出ないがモデル品質を下げるバグ——に費やされていると見積もっています。

動くモデルと壊れたモデルの差はたった 1 行のことが多い：`zero_grad()` の抜け、転置の間違い、学習率の 10 倍ズレ。Karpathy の "Recipe for Training Neural Networks" (2019) の冒頭：

> 「ニューラルネット最大のバグは、クラッシュしないバグである」

このレッスンでは**そういうバグの見つけ方**を学びます。

ゴールは次の4つです。

- NaN 損失、横ばい曲線、過学習、振動——よくある失敗を体系的に診断する
- 「1 バッチを過学習させる」テクニックで、モデル構造と訓練ループが正しいことを検証する
- 勾配の大きさ、活性化分布、重みノルムを観察して勾配消失/爆発を特定する
- データパイプライン・アーキテクチャ・損失関数・オプティマイザ・学習率を網羅する**デバッグチェックリスト**を構築する

---

# 1. デバッグマインドセット

「print して祈る」デバッグはもう捨てます。NN デバッグでは**フィードバックループが遅く**（訓練 1 回に数分〜数時間）、**症状が曖昧**（損失悪化の原因は 20 通りある）。だから体系的なアプローチが必要です。

**鉄則：シンプルに始め、1 つずつ複雑さを足し、各部品を独立に検証する**。

---

# 2. 典型的な 4 つの損失曲線パターン

訓練曲線を見れば**症状の 80% は判別可能**です。次の 4 パターンを覚えておけば、自分の曲線がどれに該当するか即座に分かります。

```{=latex}
\begin{center}
\begin{tikzpicture}[scale=0.7, font=\scriptsize]
  % --- (a) Healthy: 滑らかに右肩下がり ---
  \begin{scope}[xshift=0cm, yshift=0cm]
    \draw[->, gray!60] (0, 0) -- (5.5, 0) node[right]{epoch};
    \draw[->, gray!60] (0, 0) -- (0, 3.6) node[above]{loss};
    \draw[blue, very thick, smooth, domain=0.1:5, samples=50]
      plot (\x, {2.8 * exp(-0.7*\x) + 0.2});
    \node[anchor=south, font=\scriptsize\bfseries, blue] at (2.5, 3.2) {(a) Healthy};
    \node[font=\tiny, gray, align=center] at (2.5, -0.7) {滑らかに収束\\$\Rightarrow$ そのまま続行};
  \end{scope}

  % --- (b) NaN: 数ステップで爆発 ---
  \begin{scope}[xshift=7.5cm, yshift=0cm]
    \draw[->, gray!60] (0, 0) -- (5.5, 0) node[right]{epoch};
    \draw[->, gray!60] (0, 0) -- (0, 3.6) node[above]{loss};
    \draw[red, very thick]
      (0, 1.0) -- (0.5, 1.2) -- (1.0, 1.8) -- (1.5, 2.8) -- (1.8, 3.4);
    \node[red, font=\tiny, fill=white, inner sep=1pt] at (2.6, 3.2) {NaN!};
    \draw[red, dashed] (1.8, 3.4) -- (2.2, 3.4);
    \node[anchor=south, font=\scriptsize\bfseries, red] at (2.5, 3.5) {(b) Loss \(\to\) NaN};
    \node[font=\tiny, gray, align=center] at (2.5, -0.7) {数ステップで発散\\$\Rightarrow$ lr を 10 分の 1};
  \end{scope}

  % --- (c) Oscillating: 上下動 ---
  \begin{scope}[xshift=0cm, yshift=-5.5cm]
    \draw[->, gray!60] (0, 0) -- (5.5, 0) node[right]{epoch};
    \draw[->, gray!60] (0, 0) -- (0, 3.6) node[above]{loss};
    \draw[orange!80!black, very thick]
      (0, 2.8) -- (0.5, 1.4) -- (1.0, 2.6) -- (1.5, 1.2) -- (2.0, 2.4)
      -- (2.5, 1.0) -- (3.0, 2.2) -- (3.5, 1.1) -- (4.0, 2.0) -- (4.5, 1.0) -- (5.0, 1.9);
    \node[anchor=south, font=\scriptsize\bfseries, orange!80!black] at (2.5, 3.2) {(c) Oscillating};
    \node[font=\tiny, gray, align=center] at (2.5, -0.7) {上下に振動\\$\Rightarrow$ lr を下げ、バッチを増やす};
  \end{scope}

  % --- (d) Overfitting: train↓ but val↑ ---
  \begin{scope}[xshift=7.5cm, yshift=-5.5cm]
    \draw[->, gray!60] (0, 0) -- (5.5, 0) node[right]{epoch};
    \draw[->, gray!60] (0, 0) -- (0, 3.6) node[above]{loss};
    % train (青, 単調減少)
    \draw[blue, very thick, smooth, domain=0.1:5, samples=50]
      plot (\x, {2.5 * exp(-0.8*\x) + 0.15});
    % val (紫, U 字: 最初下がるが途中で上昇)
    \draw[purple, very thick, smooth, domain=0.1:5, samples=50]
      plot (\x, {2.5 * exp(-0.6*\x) + 0.4 + 0.15 * (\x - 2)^2 * (\x > 2 ? 1 : 0)});
    \node[blue, font=\tiny, fill=white, inner sep=1pt]   at (3.5, 0.4) {train};
    \node[purple, font=\tiny, fill=white, inner sep=1pt] at (4.5, 1.8) {val};
    \node[anchor=south, font=\scriptsize\bfseries] at (2.5, 3.2) {(d) Overfitting};
    \node[font=\tiny, gray, align=center] at (2.5, -0.7) {訓練$\downarrow$ 検証$\uparrow$\\$\Rightarrow$ Dropout・WD・データ拡張};
  \end{scope}
\end{tikzpicture}
\end{center}
```

**読み方**：

- **(a) Healthy**：訓練曲線が滑らかな指数減衰。何もしなくて良い。
- **(b) NaN 発散**：数ステップで損失が無限大。$\Rightarrow$ **学習率を 10 分の 1**、または `log(0)` / 0 除算をチェック。
- **(c) Oscillating**：上下動が激しく収束しない。$\Rightarrow$ **学習率を下げ、バッチサイズを増やす**。
- **(d) Overfitting**：訓練損失（青）が下がり続けるのに検証損失（紫）が**途中で上向く**。$\Rightarrow$ Dropout・Weight Decay・データ拡張・早期終了。

---

# 3. 症状 1：損失が下がらない

最も多い苦情。エポックは進むのに損失が横ばい、あるいは荒れる。

## 主な原因と対処

- **学習率が間違い**：高すぎ → 振動か NaN、低すぎ → 動かない。Adam なら $10^{-3}$、SGD なら $10^{-2}$〜$10^{-1}$ から。**3 種類（×10 ごと）必ず試してから他を疑う**。
- **死んだ ReLU**：負の入力が続くニューロンは出力 0、勾配 0、永遠に活性化しない。各 ReLU 後で**出力が 0 の割合**を表示。$> 50\%$ なら Leaky ReLU か学習率を下げる。
- **勾配消失**：sigmoid/tanh で深いネットだと勾配が指数的に縮む。最初の層がほぼ学習しない。$\Rightarrow$ ReLU/GELU、残差接続、BatchNorm。
- **勾配爆発**：逆に指数的に成長。RNN・超深層で起きる。損失が NaN。$\Rightarrow$ `torch.nn.utils.clip_grad_norm_`、学習率を下げる、正規化を入れる。

---

# 4. 症状 2：損失は下がるがモデルが悪い

訓練精度 99%、テスト精度 55%——あるいは実データで意味不明な出力。

- **過学習**：訓練データを暗記。訓練と検証の差が広がる。$\Rightarrow$ データ追加、Dropout、Weight Decay、早期終了、データ拡張。
- **データリーク**：テストが訓練に混入。精度が怪しいほど高い。原因：分割前にシャッフル、全データ統計で正規化、分割間で重複。**分割→正規化→重複チェック**の順を厳守。
- **ラベルエラー**：実データセットの 5〜10% のラベルが間違っている（Northcutt 2021）。モデルがノイズを学ぶ。$\Rightarrow$ Confident Learning で誤ラベル検出、または高損失サンプル無視。

---

# 5. 症状 3：損失が NaN／Inf

- **学習率が高すぎ**：重みが爆発。$\Rightarrow$ 10 分の 1。
- **`log(0)` または `log(負)`**：交差エントロピーで `log(p)` が `p=0` なら無限大。$\Rightarrow$ `p` を `[\varepsilon, 1-\varepsilon]`（$\varepsilon = 10^{-7}$）に clamp。
- **ゼロ除算**：BatchNorm が定数バッチで分散 0。$\Rightarrow$ 分母に $\varepsilon$（PyTorch 標準は OK、自作実装は確認）。
- **数値オーバーフロー**：softmax の `exp` で大きな値が Inf に。$\Rightarrow$ **log-sum-exp トリック**：`exp` 前に `max` を引く。

---

# 6. 5 つの強力な診断テクニック

## (1) 勾配チェック — 解析勾配と数値勾配を比較

backward 実装にバグがあるか確認する究極の方法：

$$
\text{grad}_{\text{num}} = \frac{\mathcal{L}(w + \varepsilon) - \mathcal{L}(w - \varepsilon)}{2 \varepsilon}
$$

$$
\text{rel\_diff} = \frac{|\text{grad}_{\text{analytical}} - \text{grad}_{\text{num}}|}{\max(|\text{grad}_{\text{analytical}}|, |\text{grad}_{\text{num}}|, 10^{-8})}
$$

- $\text{rel\_diff} < 10^{-5}$：OK
- $\text{rel\_diff} > 10^{-3}$：ほぼ確実にバグ

## (2) 活性化統計のモニタリング

| 状態 | 平均 | 標準偏差 | 診断 |
|---|---|---|---|
| Healthy | $\approx 0$ | $\approx 1$ | 正常 |
| Saturated | $\gg 0$ または $\ll 0$ | $\approx 0$ | 極値に張り付き |
| Dead | $0$ | $0$ | ニューロン死亡 |
| Exploding | $\gg 10$ | $\gg 10$ | 際限なく成長 |

各層の出力 mean/std/zero 比率を訓練中に追跡。

## (3) 勾配フロー可視化

各層の勾配の平均絶対値を**棒グラフ**で。健全なら全層でほぼ同じ大きさ。
**前層 vs 後層で 1000 倍以上の差があれば勾配消失**。

## (4) Overfit-One-Batch テスト — 深層学習で**最も重要**なデバッグ

8〜32 サンプルの 1 バッチを取り、100+ ステップ訓練。**損失がほぼ 0、訓練精度 100% に達するべき**。
**達しなければモデルか訓練ループに根本的バグ**——フル訓練に進む前にここで止める。

このテストが捕まえるバグ：

- 壊れた損失関数
- 壊れた backward
- モデル容量不足
- Optimizer がモデルパラメータに繋がっていない
- データとラベルの不一致

**所要 30 秒、節約時間は数時間**。フル訓練に入る前に必ず走らせる習慣を。

## (5) Learning Rate Finder（Leslie Smith, 2017）

学習率を 1 エポックかけて $10^{-7}$ から 10 まで指数増加させ、損失を記録。**損失が最も急速に下がる lr の 10 分の 1 が最適**。

---

# 7. PyTorch のよくあるバグ

| バグ | 症状 | 修正 |
|---|---|---|
| `optimizer.zero_grad()` 忘れ | 勾配累積、損失が振動 | `loss.backward()` 前に追加 |
| `model.eval()` 忘れ | Dropout・BN が訓練モード、テスト結果がばらつく | `model.eval()` + `torch.no_grad()` |
| テンソル形状の誤り | 暗黙ブロードキャストで誤結果（エラー無し）| デバッグ中は全演算後に `.shape` を表示 |
| CPU/GPU 不一致 | `RuntimeError: expected CUDA tensor` | モデルとデータ両方を `.to(device)` |
| detach 忘れ | 計算グラフが膨張、OOM | `.detach()` or `torch.no_grad()` |
| 破壊的演算が autograd を壊す | `modified by in-place operation` | `x += 1` を `x = x + 1` に |
| データ未正規化 | 損失が偶然レベルから動かない | 平均 0・標準偏差 1 に正規化 |
| ラベル dtype 違い | `CrossEntropy` は `Long` を期待 | `labels.long()` でキャスト |

---

# 8. マスター診断表

| 症状 | 原因候補 | 最初に試すこと |
|---|---|---|
| 損失が $-\log(1/K)$ で固定 | 一様分布を出力（K クラス）| データパイプライン、ラベル対応を確認 |
| 数ステップで NaN | lr が高すぎ | lr を 10 分の 1 |
| 初回から NaN | `log(0)` か 0 除算 | `\varepsilon` を log・除算に追加 |
| 激しく振動 | lr 高過ぎ or バッチ小過ぎ | lr 下げ、バッチ増やす |
| 下がってからプラトー | 終盤の lr が高すぎ | LR スケジュール（cosine/step）|
| 訓練 high・テスト low | 過学習 | Dropout、WD、データ追加 |
| 訓練＝テスト＝偶然レベル | 全く学べていない | Overfit-one-batch テスト |
| 訓練＝テストだが低 | 未学習 | モデルを大きく、特徴を増やす |
| 勾配全部 0 | Dead ReLU か detached グラフ | Leaky ReLU、`.requires_grad` 確認 |
| OOM | バッチ大過ぎ or グラフ未解放 | バッチ縮小、評価で `torch.no_grad()` |

---

# Build It — 診断ツールキット

PyTorch の hook 機構で活性化・勾配を全層から記録するデバッガクラス。

## NetworkDebugger（活性化・勾配を hook で収集）

```python
import torch, torch.nn as nn, math

class NetworkDebugger:
    def __init__(self, model):
        self.model = model
        self.activation_stats = {}
        self.gradient_stats = {}
        self.loss_history = []
        self.hooks = []
        self._register_hooks()

    def _register_hooks(self):
        for name, m in self.model.named_modules():
            if isinstance(m, (nn.Linear, nn.Conv2d, nn.ReLU, nn.LeakyReLU)):
                self.hooks.append(m.register_forward_hook(self._act_hook(name)))
                self.hooks.append(m.register_full_backward_hook(self._grad_hook(name)))

    def _act_hook(self, name):
        def hook(_m, _i, out):
            with torch.no_grad():
                o = out.detach().float()
                self.activation_stats[name] = {
                    "mean": o.mean().item(), "std": o.std().item(),
                    "fraction_zero": (o == 0).float().mean().item(),
                }
        return hook

    def _grad_hook(self, name):
        def hook(_m, _gi, grad_out):
            if grad_out[0] is not None:
                with torch.no_grad():
                    g = grad_out[0].detach().float()
                    self.gradient_stats[name] = {
                        "abs_mean": g.abs().mean().item(),
                        "max": g.abs().max().item(),
                    }
        return hook

    def check_activations(self):
        issues = []
        for name, s in self.activation_stats.items():
            if s["fraction_zero"] > 0.5:
                issues.append(f"DEAD_NEURONS: {name} {s['fraction_zero']:.0%} zeros")
            if abs(s["mean"]) > 10:
                issues.append(f"EXPLODING: {name} mean={s['mean']:.2f}")
        return issues or ["HEALTHY"]

    def check_gradients(self):
        mags = [(n, s["abs_mean"]) for n, s in self.gradient_stats.items()]
        issues = []
        for n, m in mags:
            if m < 1e-7: issues.append(f"VANISHING: {n}")
            if m > 100:  issues.append(f"EXPLODING: {n}")
        if len(mags) >= 2 and mags[-1][1] > 0 and mags[0][1] / mags[-1][1] > 100:
            issues.append(f"GRADIENT_RATIO: first/last = {mags[0][1]/mags[-1][1]:.0f}x")
        return issues or ["HEALTHY"]
```

PyTorch の `register_forward_hook` / `register_full_backward_hook` は**モデルコードを書き換えずに**全層に観測点を仕込めます。

## Overfit-One-Batch テスト関数

```python
def overfit_one_batch(model, x, y, criterion, lr=0.01, steps=200):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    model.train()
    for step in range(steps):
        optimizer.zero_grad()
        loss = criterion(model(x), y)
        loss.backward()
        optimizer.step()
        if step % 50 == 0 or step == steps - 1:
            print(f"  Step {step:3d}: loss={loss.item():.6f}")
    if loss.item() > 0.1:
        print("FAIL: モデルか訓練ループにバグあり。フル訓練に進まない。")
        return False
    print("PASS: 損失が収束、訓練ループは健全")
    return True
```

## Learning Rate Finder

```python
def find_learning_rate(model, x, y, criterion, start=1e-7, end=10, steps=100):
    import copy
    backup = copy.deepcopy(model.state_dict())
    opt = torch.optim.SGD(model.parameters(), lr=start)
    mult = (end / start) ** (1 / steps)
    results, best = [], float("inf")
    lr = start
    for _ in range(steps):
        opt.zero_grad()
        loss = criterion(model(x), y)
        if math.isnan(loss.item()) or loss.item() > best * 10:
            break
        best = min(best, loss.item())
        results.append((lr, loss.item()))
        loss.backward()
        opt.step()
        lr *= mult
        for g in opt.param_groups: g["lr"] = lr
    model.load_state_dict(backup)
    if len(results) >= 10:
        min_idx = min(range(len(results)), key=lambda i: results[i][1])
        suggested = results[max(0, min_idx - 10)][0]
        print(f"Suggested learning rate: {suggested:.2e}")
    return results
```

---

# Use It — PyTorch 標準と W&B / TensorBoard

## 異常検出モードで NaN の発生箇所を即座に特定

```python
with torch.autograd.detect_anomaly():
    output = model(x)
    loss = criterion(output, y)
    loss.backward()
```

NaN/Inf が出た瞬間に**どの演算が原因か**スタックトレースで分かります。本番訓練では遅いので、デバッグ時のみ有効化。

## Weights & Biases

```python
import wandb
wandb.init(project="debug-training")
for epoch in range(100):
    loss = train_one_epoch()
    wandb.log({
        "loss": loss,
        "lr": optimizer.param_groups[0]["lr"],
        "grad_norm": torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf")),
    })
    for name, p in model.named_parameters():
        if p.grad is not None:
            wandb.log({f"grad/{name}": wandb.Histogram(p.grad.cpu().numpy())})
```

## フル訓練前のチェックリスト

1. **Overfit-one-batch テスト**を走らせる。失敗したら止める。
2. モデル要約を表示——パラメータ数が妥当か。
3. ランダムデータで 1 回 forward——出力形状を確認。
4. 5 エポック訓練——損失が減るか確認。
5. 活性化統計を確認——死んだ層も爆発もない。
6. 勾配フロー確認——消失も爆発もない。
7. データパイプライン検証——ランダム 5 サンプルとラベルを目視。

---

# AIとのつながり

| 概念 | どこで使われるか |
|---|---|
| Overfit-One-Batch | あらゆる ML プロジェクトの最初のステップ |
| 勾配チェック | 自作 backward のテスト、研究用カスタム層の検証 |
| 活性化/勾配 hook | 大規模訓練の自動モニタリング |
| `detect_anomaly` | NaN 原因の特定、研究コードでの初期デバッグ |
| LR Finder | Kaggle・fast.ai 流の高速プロトタイピング |
| W&B/TensorBoard | 産業界の標準モニタリング、再現性確保 |
| 勾配クリッピング | LLM 訓練の必須要素 |

---

# 演習

1. **勾配爆発検出器**を `NetworkDebugger` に追加。閾値超で勾配クリッピング値を自動提案。正規化なしの 20 層ネットで検証。
2. **Dead Neuron 復活関数**を書け：常時 0 を出す ReLU を検出し、入ってくる重みを Kaiming で再初期化。70% 以上が死んだネットで回復するか確認。
3. **LR Finder の可視化**：`find_learning_rate` を CSV 保存に拡張し、別スクリプトで matplotlib で曲線を描く。ResNet-18 / CIFAR-10 で最適 lr を特定せよ。
4. **データパイプライン検証器**：分割間の重複、ラベル分布偏り（>10:1）、入力正規化（平均 0・std 1 近傍）、NaN/Inf 値を検出する関数。意図的に壊したデータで動作確認。
5. **実バグデバッグ**：Lesson 10 のミニフレームワークに微妙なバグ（例：backward で重み行列を転置）を仕込み、勾配チェックで「どのパラメータの勾配が間違っているか」正確に特定。デバッグ過程を文書化せよ。

---

# 用語集

| 用語 | よく言われる説明 | 本当の意味 |
|---|---|---|
| サイレントバグ | 「動くが結果がおかしい」 | エラーは出ないがモデル品質を下げるバグ。ML での主要な失敗モード |
| Dead ReLU | 「ニューロンが死んだ」 | 入力が常に負で出力 0・勾配 0、永遠に更新されない ReLU |
| 勾配消失 | 「早い層が学ばない」 | 勾配が層を遡るにつれ指数的に縮み、最初の層がほぼ凍結 |
| 勾配爆発 | 「Loss が NaN になった」 | 勾配が指数的に成長、重み更新がオーバーフロー |
| 勾配チェック | 「backprop の検証」 | 解析勾配と数値勾配（有限差分）を比較してバグを発見 |
| Overfit-one-batch | 「最重要のデバッグテスト」 | 小さな 1 バッチで損失をほぼ 0 まで下げる。できなければ根本的に壊れている |
| LR Finder | 「最適 lr を掃き出す」 | 1 エポックで lr を指数増加、損失発散直前の値を採用 |
| データリーク | 「テストデータが訓練に混入」 | 分割間の情報汚染で精度が見かけ上高くなる |
| 活性化統計 | 「層の健全性を監視」 | 各層出力の mean・std・zero 比率で死亡/飽和/爆発を検出 |
| 勾配クリッピング | 「勾配の上限を切る」 | グローバル norm がしきい値を超えたら縮小、爆発を防ぐ |

---

# さらに学ぶ

- Andrej Karpathy: ["A Recipe for Training Neural Networks"](https://karpathy.github.io/2019/04/25/recipe/) — 「クラッシュしないバグ」の体系的ガイド
- Smith (2017): "Cyclical Learning Rates" — LR Range Test の原論文
- Northcutt et al. (2021): "Pervasive Label Errors in Test Sets" — ImageNet 等のラベル誤り 3〜6% を実証
- Zhang et al. (2017): "Understanding Deep Learning Requires Rethinking Generalization" — Overfit-one-batch テストが効く理論的根拠（NN がランダムラベルすら暗記できる）
- [PyTorch `torch.autograd.detect_anomaly`](https://pytorch.org/docs/stable/autograd.html#anomaly-detection) — NaN/Inf を発生箇所で捕捉
