---
title: "マルチ物体追跡と動画メモリ"
subtitle: "追跡 = 検出 + 対応付け。毎フレーム検出。現フレームの検出を前フレームのトラックに ID でマッチさせる"
author: "AI Engineering from Scratch — Phase 4 / Lesson 27"
lang: ja
---

# はじめに — 追跡が解く「同じ物体」問題

検出器は**単一フレーム内の物体位置**を教えます。**追跡器**はフレーム $t$ の検出が**フレーム $t-1$ のどの物体と同じか**を教えます。これがなければ「線を横切る物体をカウント」「遮蔽中のボールを追う」「車 #4 がレーンに 8 秒間留まっている」のいずれもできません。

追跡はあらゆる動画製品の必須要素：**スポーツ分析・監視・自動運転・医療動画解析・野生動物モニタリング**。コアな構成要素は共通：

1. **フレームごとの検出器**
2. **動きモデル**（Kalman フィルタなど）
3. **対応付け**（Hungarian アルゴリズムで IoU / cosine / 学習済み特徴）
4. **トラックライフサイクル**（誕生・更新・消滅）

2026 年は 2 つの新パターン：**SAM 2 のメモリベース追跡**（動きモデルではなく特徴メモリで対応付け）と **SAM 3.1 Object Multiplex**（同概念多インスタンスの共有メモリ）。**本レッスンは古典スタックを先に、メモリベースを後に**。

ゴールは次の4つです。

- 追跡 by 検出 vs クエリベース追跡を区別、各アルゴリズムファミリー（SORT・DeepSORT・ByteTrack・BoT-SORT・SAM 2・SAM 3.1）の特徴
- 古典追跡 by 検出のために **IoU + Hungarian 割当**をゼロから実装
- **SAM 2 のメモリバンク**が遮蔽を IoU ベースよりよく扱う理由
- **3 つの追跡メトリック**（MOTA・IDF1・HOTA）と用途別の選択

---

# 1. Hungarian マッチング — 追跡の核

2 フレーム間で「前フレームのトラック」と「現フレームの検出」を最適マッチング：

```{=latex}
\begin{center}
\begin{tikzpicture}[scale=0.65, font=\scriptsize,
  trk/.style={draw, circle, fill=blue!20, minimum size=8mm, font=\tiny\bfseries},
  det/.style={draw, circle, fill=green!20, minimum size=8mm, font=\tiny\bfseries}
]
  % ===== 上：前フレーム t-1 のトラック =====
  \node[font=\bfseries, blue!70!black] at (-7, 5.5) {フレーム $t-1$};
  \node[font=\tiny, gray] at (-7, 5.0) {既存トラック};

  \node[trk] (T1) at (-7, 3.5) {$T_1$};
  \node[trk] (T2) at (-7, 2.0) {$T_2$};
  \node[trk] (T3) at (-7, 0.5) {$T_3$};

  % ===== 下：現フレーム t の検出 =====
  \node[font=\bfseries, green!50!black] at (7, 5.5) {フレーム $t$};
  \node[font=\tiny, gray] at (7, 5.0) {新規検出};

  \node[det] (D1) at (7, 3.8) {$D_1$};
  \node[det] (D2) at (7, 2.3) {$D_2$};
  \node[det] (D3) at (7, 0.8) {$D_3$};
  \node[det, fill=red!20] (D4) at (7, -0.7) {$D_4$};

  % ===== IoU 行列（中央）=====
  \node[font=\bfseries] at (0, 5.5) {IoU 行列（コスト = $1 - \text{IoU}$）};

  % 4×3 グリッド
  \foreach \i in {0,1,2} {
    \foreach \j in {0,1,2,3} {
      \pgfmathsetmacro{\xx}{-2.5 + \j * 1}
      \pgfmathsetmacro{\yy}{4 - \i * 1}
      \draw[gray!50] (\xx, \yy) rectangle (\xx + 1, \yy + 1);
    }
  }

  % 行ラベル
  \foreach \i/\lab in {0/$T_1$, 1/$T_2$, 2/$T_3$} {
    \pgfmathsetmacro{\yy}{4.5 - \i * 1}
    \node[font=\tiny, anchor=east] at (-2.6, \yy) {\lab};
  }
  % 列ラベル
  \foreach \j/\lab in {0/$D_1$, 1/$D_2$, 2/$D_3$, 3/$D_4$} {
    \pgfmathsetmacro{\xx}{-2 + \j * 1}
    \node[font=\tiny, anchor=south] at (\xx, 5.1) {\lab};
  }

  % セルの値（IoU、対角に近い高いセルが最適マッチ）
  % T1-D1: 0.85（高、マッチ）
  \fill[green!40, opacity=0.7] (-2.5, 4) rectangle (-1.5, 5);
  \node[font=\tiny\bfseries, green!50!black] at (-2.0, 4.5) {0.85};
  % T1-D2..D4: 低
  \node[font=\tiny, gray] at (-1.0, 4.5) {0.05};
  \node[font=\tiny, gray] at ( 0.0, 4.5) {0.02};
  \node[font=\tiny, gray] at ( 1.0, 4.5) {0.00};

  % T2-D2: 0.78（マッチ）
  \node[font=\tiny, gray] at (-2.0, 3.5) {0.10};
  \fill[green!40, opacity=0.7] (-1.5, 3) rectangle (-0.5, 4);
  \node[font=\tiny\bfseries, green!50!black] at (-1.0, 3.5) {0.78};
  \node[font=\tiny, gray] at ( 0.0, 3.5) {0.08};
  \node[font=\tiny, gray] at ( 1.0, 3.5) {0.01};

  % T3-D3: 0.72（マッチ）
  \node[font=\tiny, gray] at (-2.0, 2.5) {0.00};
  \node[font=\tiny, gray] at (-1.0, 2.5) {0.05};
  \fill[green!40, opacity=0.7] (-0.5, 2) rectangle (0.5, 3);
  \node[font=\tiny\bfseries, green!50!black] at (0.0, 2.5) {0.72};
  \node[font=\tiny, gray] at ( 1.0, 2.5) {0.03};

  % マッチ矢印（緑、強い）
  \draw[->, green!50!black, very thick] (T1) -- (-2.5, 4.5) -- (1.5, 4.5) -- (D1);
  \draw[->, green!50!black, very thick] (T2) -- (-2.5, 3.5) -- (-0.5, 3.5) -- (-0.5, 3) -- (1.5, 3.0) -- (D2);
  \draw[->, green!50!black, very thick] (T3) -- (-2.5, 2.5) -- (0.5, 2.5) -- (1.5, 1.5) -- (D3);

  % D4 は新規（赤、未マッチ）
  \draw[->, red!70, very thick, dashed] (-2.5, 0.5) -- (1.5, -0.7);
  \node[font=\tiny, red!70!black, align=center, anchor=west] at (1.7, -0.7) {新規誕生\\$T_4$};

  % キャプション
  \node[font=\tiny, gray, align=center] at (0, -1.8)
    {Hungarian アルゴリズムが\textbf{総コスト最小の 1 対 1 割当}を見つける\\
     高 IoU セル（緑）= マッチ、未マッチ検出（赤）= 新規トラック誕生};
\end{tikzpicture}
\end{center}
```

**読み方**：

- **左**：前フレーム $t-1$ の既存トラック $T_1, T_2, T_3$（青）
- **右**：現フレーム $t$ の検出 $D_1, D_2, D_3, D_4$（緑）
- **中央**：**IoU 行列**——各 (トラック, 検出) ペアの IoU。高い値（緑、対角に近い）が最良マッチ
- **Hungarian アルゴリズム**が**総コスト（$1 - \text{IoU}$）最小の 1 対 1 割当**を選ぶ
- $T_1{-}D_1, T_2{-}D_2, T_3{-}D_3$ が高 IoU でマッチ。$D_4$ は未マッチ → **新規トラック $T_4$ 誕生**

---

# 2. 追跡 by 検出の全体ループ

```
フレーム t →[Detector]→ 検出 D_t
                ↓
       Hungarian 割当 ←  動きモデル予測（Kalman）← トラック T_{t-1}
                ↓                                          ↑
   マッチ → 更新   未マッチトラック → エイジ加算 → 一定超で削除
   未マッチ検出 → 新規トラック誕生                          ↓
                ↓                                          ↑
            フレーム t のトラック T_t  ─────────────────────┘
```

**2026 年のあらゆる追跡器がこのループのバリエーション**：

| 追跡器 | 特徴 |
|---|---|
| **SORT** (2016) | Kalman + IoU Hungarian、シンプル・高速・外見モデルなし |
| **DeepSORT** (2017) | SORT + CNN 外見特徴（ReID 埋め込み）、交差処理改善 |
| **ByteTrack** (2021) | 低信頼度検出を 2 段階目で対応付け、外見特徴不要・MOT17 トップ性能 |
| **BoT-SORT** (2022) | Byte + カメラ動き補償 + ReID |
| **StrongSORT / OC-SORT** | ByteTrack 子孫、より良い動きと外見 |

---

# 3. Kalman フィルタ — 動き予測

**Kalman フィルタ**はトラックごとの状態 $(x, y, w, h, dx, dy, dw, dh)$ と共分散を保持。
各フレームで：

1. **予測**：定速度モデルで状態を進める
2. **更新**：マッチした検出で補正

予測の不確実性が高いとき検出をより信頼。**滑らかな軌道**と**短い遮蔽（1〜5 フレーム）を跨ぐ追跡継続**を実現。
**あらゆる古典追跡器が動き予測ステップで Kalman を使う**。

---

# 4. Hungarian アルゴリズム

$M \times N$ コスト行列（トラック × 検出）から**総コスト最小の 1 対 1 割当**を見つける。
コストは通常 $1 - \text{IoU}(\text{track}, \text{det})$ または外見特徴の負 cosine 類似度。
実行時間 $O((M+N)^3)$、$M, N \le 1000$ で Python の `scipy.optimize.linear_sum_assignment` で十分高速。

---

# 5. ByteTrack の核アイデア

標準追跡器は**低信頼度検出**（< 0.5）を捨てる。**ByteTrack はそれらを 2 段階目候補として保持**：

1. **1 段階目**：高信頼度検出にトラックをマッチ
2. **2 段階目**：未マッチトラックを**低信頼度検出**に少し緩い IoU しきい値でマッチ

→ **短い遮蔽からの復帰、群衆付近の ID スイッチを抑える**。

---

# 6. SAM 2 メモリベース追跡

SAM 2 は動画を**インスタンス別の時空メモリバンク**で扱います。あるフレームでプロンプト（クリック・ボックス・テキスト）が与えられると、インスタンスをメモリにエンコード。後続フレームでは、**メモリが新フレーム特徴に cross-attend**、デコーダが同じインスタンスのマスクを生成。

**Kalman フィルタも Hungarian 割当もなし**。対応付けが**メモリ-attention の演算に暗黙的**に含まれる。

| 長所 | 短所 |
|---|---|
| **大きな遮蔽に頑健**（メモリが多フレームを跨いで ID を保持）| ByteTrack より多物体追跡では遅い |
| SAM 3 のテキストプロンプトと組み合わせて**オープン語彙** | メモリバンクが成長、コンテキストウィンドウを制限 |
| **動きモデル不要** | — |

---

# 7. SAM 3.1 Object Multiplex

以前の SAM 2 / SAM 3 追跡はインスタンス別メモリバンク——**50 物体なら 50 バンク**。
**Object Multiplex（2026 年 3 月）**は**インスタンス別クエリトークン**を使って 1 つの**共有メモリ**に統合。**コストがインスタンス数に対し sub-linear にスケール**。

**2026 年の群衆追跡（コンサート観衆・倉庫作業員・交通交差点）の新デフォルト**。

---

# 8. 知るべき 3 メトリック

| メトリック | 内容 |
|---|---|
| **MOTA**（Multi-Object Tracking Accuracy）| $1 - (FN + FP + \text{ID スイッチ}) / \text{GT}$。検出と対応付けの失敗を 1 数値に混ぜる |
| **IDF1**（ID F1）| ID 精度と再現率の調和平均。**各 GT トラックが時間を通じて ID を保つ程度に特化**、ID スイッチ敏感タスクに最適 |
| **HOTA**（Higher Order Tracking Accuracy）| **検出精度（DetA）と対応付け精度（AssA）に分解**。2020 年以降のコミュニティ標準、最も包括的 |

**用途別**：監視（誰が誰か）→ **IDF1**。スポーツ分析（パスのカウント）→ **HOTA**。一般的学術比較 → **HOTA**。

---

# Build It — 実装

## IoU ベースのコスト行列

```python
import numpy as np

def bbox_iou(a, b):
    """a, b: (N, 4) の [x1, y1, x2, y2]、戻り値 (N_a, N_b) IoU 行列"""
    ax1, ay1, ax2, ay2 = a[:, 0], a[:, 1], a[:, 2], a[:, 3]
    bx1, by1, bx2, by2 = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
    inter_x1 = np.maximum(ax1[:, None], bx1[None, :])
    inter_y1 = np.maximum(ay1[:, None], by1[None, :])
    inter_x2 = np.minimum(ax2[:, None], bx2[None, :])
    inter_y2 = np.minimum(ay2[:, None], by2[None, :])
    inter = (np.clip(inter_x2 - inter_x1, 0, None)
             * np.clip(inter_y2 - inter_y1, 0, None))
    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    union = area_a[:, None] + area_b[None, :] - inter
    return inter / np.clip(union, 1e-8, None)
```

## 最小 SORT 風追跡器

```python
from scipy.optimize import linear_sum_assignment

class Track:
    def __init__(self, tid, bbox, frame):
        self.id = tid
        self.bbox = bbox
        self.last_frame = frame
        self.hits = 1

    def update(self, bbox, frame):
        self.bbox = bbox
        self.last_frame = frame
        self.hits += 1

class SimpleTracker:
    def __init__(self, iou_threshold=0.3, max_age=5):
        self.tracks = []
        self.next_id = 1
        self.iou_threshold = iou_threshold
        self.max_age = max_age

    def step(self, detections, frame):
        if not self.tracks:
            for d in detections:
                self.tracks.append(Track(self.next_id, d, frame))
                self.next_id += 1
            return [(t.id, t.bbox) for t in self.tracks]

        track_boxes = np.array([t.bbox for t in self.tracks])
        det_boxes = np.array(detections) if len(detections) else np.empty((0, 4))

        iou = bbox_iou(track_boxes, det_boxes) if len(det_boxes) else np.zeros((len(track_boxes), 0))
        cost = 1 - iou
        cost[iou < self.iou_threshold] = 1e6                              # 低 IoU はマッチ禁止

        matched_track, matched_det = set(), set()
        if cost.size > 0:
            row, col = linear_sum_assignment(cost)                        # Hungarian
            for r, c in zip(row, col):
                if cost[r, c] < 1.0:
                    self.tracks[r].update(det_boxes[c], frame)
                    matched_track.add(r); matched_det.add(c)

        # 未マッチ検出 → 新規トラック誕生
        for i, d in enumerate(det_boxes):
            if i not in matched_det:
                self.tracks.append(Track(self.next_id, d, frame))
                self.next_id += 1

        # 古いトラック削除
        self.tracks = [t for t in self.tracks if frame - t.last_frame <= self.max_age]
        return [(t.id, t.bbox) for t in self.tracks]
```

**60 行**。実システムは Kalman 予測・ByteTrack の 2 段階 re-match・外見特徴を追加。

## 合成軌道テスト

```python
def synthetic_frames(num_frames=20, num_objects=3, H=240, W=320, seed=0):
    rng = np.random.default_rng(seed)
    starts = rng.uniform(20, 200, size=(num_objects, 2))
    velocities = rng.uniform(-5, 5, size=(num_objects, 2))
    frames = []
    for f in range(num_frames):
        dets = []
        for i in range(num_objects):
            cx, cy = starts[i] + f * velocities[i]
            dets.append([cx - 10, cy - 10, cx + 10, cy + 10])
        frames.append(dets)
    return frames

tracker = SimpleTracker()
for f, dets in enumerate(synthetic_frames()):
    tracks = tracker.step(dets, f)
```

直線運動の 3 物体が**全 20 フレームを通じて ID を保つ**べき。

## ID スイッチメトリック

```python
def count_id_switches(tracks_per_frame, gt_per_frame):
    prev_assignment = {}
    switches = 0
    for tracks, gts in zip(tracks_per_frame, gt_per_frame):
        if not tracks or not gts: continue
        t_boxes = np.array([b for _, b in tracks])
        g_boxes = np.array([b for _, b in gts])
        iou = bbox_iou(g_boxes, t_boxes)
        for g_idx, (gt_id, _) in enumerate(gts):
            j = iou[g_idx].argmax()
            if iou[g_idx, j] > 0.5:
                t_id = tracks[j][0]
                if gt_id in prev_assignment and prev_assignment[gt_id] != t_id:
                    switches += 1
                prev_assignment[gt_id] = t_id
    return switches
```

**簡易 IDF1 風メトリック**：GT 物体が割り当てられた予測 ID を変えた回数を数える。本格 MOTA/IDF1/HOTA ツールは `py-motmetrics` と `TrackEval`。

---

# Use It — 2026 年の本番追跡器

| ツール | 用途 |
|---|---|
| **`ultralytics`** | YOLOv8 + ByteTrack/BoT-SORT 内蔵。`model.track(source, tracker="bytetrack.yaml")`、**デフォルト** |
| **`supervision`** (Roboflow) | ByteTrack ラッパー + アノテーションユーティリティ |
| **SAM 2 / SAM 3.1** | `processor.track()` でメモリベース追跡 |
| **カスタムスタック** | 検出器（YOLOv8/RT-DETR）+ `sort-tracker` / `OC-SORT` / `StrongSORT` |

## 選び方

| シーン | 推奨 |
|---|---|
| 歩行者・車・箱を 30+ fps | **ByteTrack + ultralytics** |
| 群衆内の同クラス多インスタンス | **SAM 3.1 Object Multiplex** |
| 識別可能外見の重遮蔽 | **DeepSORT / StrongSORT**（ReID 特徴） |
| スポーツ / 複雑な相互作用 | **BoT-SORT** または学習済み追跡器（MOTRv3）|

---

# AIとのつながり

| 概念 | どこで使われるか |
|---|---|
| 追跡 by 検出 | 自動運転・監視・スポーツ分析の標準 |
| Kalman フィルタ | レーダー・ナビゲーション・センサー融合 |
| Hungarian アルゴリズム | LLM evaluation（ROUGE 等）の文整合にも |
| ByteTrack | 動画分析の事実上デフォルト |
| DeepSORT ReID | 人物再識別、空港 / 駅監視 |
| SAM 2 メモリ追跡 | 動画編集・モーションキャプチャ・ゲーム実況解析 |
| Object Multiplex | コンサート観衆追跡、群衆密度推定 |
| HOTA | MOT Challenge ベンチマークの公式メトリック |

---

# 演習

1. **(易)** 上の合成追跡器を 3・10・30 物体で実行、各々の **ID スイッチ数**を報告。単純 IoU 対応付けが失敗し始める場所を特定。
2. **(中)** **定速度 Kalman 予測**ステップを対応付け前に追加。短い（2-3 フレーム）遮蔽が ID スイッチを起こさなくなることを示せ。
3. **(難)** SAM 2 のメモリベース追跡器（`transformers` 経由）を代替バックエンドとして統合。30 秒群衆クリップで SimpleTracker と SAM 2 を比較、**5 人の目立つ人物の手動 ID** に対し ID スイッチ数を比較。

---

# 用語集

| 用語 | よく言われる説明 | 本当の意味 |
|---|---|---|
| 追跡 by 検出 | 「検出してから対応付け」 | フレームごと検出 + Hungarian 割当（IoU / 外見） |
| Kalman フィルタ | 「動き予測」 | 線形動力学 + 共分散、滑らかな軌道と遮蔽処理 |
| Hungarian アルゴリズム | 「最適割当」 | 最小コスト 2 部マッチング、`scipy.optimize.linear_sum_assignment` |
| ByteTrack | 「低信頼度 2 段階目」 | 未マッチトラックを低信頼度検出に再マッチ、短遮蔽から復帰 |
| DeepSORT | 「SORT + 外見」 | フレーム間マッチング用 ReID 特徴を追加、ID 保持改善 |
| メモリバンク | 「SAM 2 のトリック」 | インスタンス別時空特徴をフレーム間で格納、cross-attention で明示的対応付けを置換 |
| Object Multiplex | 「SAM 3.1 共有メモリ」 | インスタンス別クエリ付き単一メモリ、多物体追跡を高速化 |
| HOTA | 「現代追跡メトリック」 | 検出と対応付け精度に分解、コミュニティ標準 |

---

# さらに学ぶ

- Bewley et al. (2016): [SORT](https://arxiv.org/abs/1602.00763) — 最小限の追跡 by 検出
- Wojke et al. (2017): [DeepSORT](https://arxiv.org/abs/1703.07402) — 外見特徴追加
- Zhang et al. (2022): [ByteTrack](https://arxiv.org/abs/2110.06864) — 低信頼度 2 段階目
- Aharon et al. (2022): [BoT-SORT](https://arxiv.org/abs/2206.14651) — カメラ動き補償
- Luiten et al. (2020): [HOTA](https://arxiv.org/abs/2009.07736) — 分解追跡メトリック
- [SAM 2 動画セグメンテーション (Meta, 2024)](https://ai.meta.com/sam2/) — メモリベース追跡器
- [SAM 3.1 Object Multiplex (Meta, 2026 年 3 月)](https://ai.meta.com/blog/segment-anything-model-3/)
