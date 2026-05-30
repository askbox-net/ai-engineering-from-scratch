---
title: "OCR と文書理解"
subtitle: "OCR は 3 段階のパイプライン——テキストボックス検出 → 文字認識 → レイアウト整列。現代の OCR システムは段階を再編または統合する"
author: "AI Engineering from Scratch — Phase 4 / Lesson 19"
lang: ja
---

# はじめに — テキスト画像から構造化データへ

テキストが詰まった画像はどこにでもあります：レシート、請求書、ID、スキャン本、書式、ホワイトボード、看板、スクリーンショット。**画素から構造化データを抽出する**——文字だけでなく「これは合計金額」——のは応用ビジョンで最も高価値な問題のひとつ。

分野は **3 つのスキル層**に分かれます：

1. **OCR 本体**：画素 → テキスト
2. **レイアウト解析**：OCR 出力を領域へ（タイトル・本文・表・ヘッダ）
3. **文書理解**：レイアウトから構造化フィールドを抽出（`invoice_total = $42.50`）

各層に古典 / 現代アプローチがあり、「画像からテキスト」と「このレシートから合計金額」の間のギャップは**多くのチームが見積もるより大きい**。

ゴールは次の4つです。

- 古典 OCR パイプライン（detect → recognize → layout）と現代の end-to-end 代替（Donut・Qwen-VL-OCR）
- **CTC（Connectionist Temporal Classification）** 損失を実装、系列対系列 OCR 訓練
- 訓練なしの本番文書解析に PaddleOCR / EasyOCR を使う
- OCR・レイアウト解析・文書理解を区別し、タスクに合うツールを選ぶ

---

# 1. 古典パイプライン

```
画像
 → 1. テキスト検出（DB・EAST・CRAFT）→ 単語/行のバウンディングボックス
 → 2. 各領域をクロップ
 → 3. 認識（CRNN + CTC）→ 文字列
 → 4. レイアウト整列 → 読み順テキスト
```

- **テキスト検出**：行単位または単語単位の四角形を生成
- **認識**：各領域を固定高さにクロップ、CNN + BiLSTM + CTC で文字列生成
- **レイアウト**：読み順を再構成（ラテン文字は左→右・上→下、アラビア語と日本語は異なる）

---

# 2. CTC — アラインメントなし損失

OCR 認識は**固定長の特徴マップから可変長の系列**を出力します。CTC (Graves ら 2006) は**文字レベルアラインメントなしで訓練可能**——モデルは各時刻に「語彙 + blank」上の分布を出し、CTC 損失は「繰り返し統合 + blank 削除でターゲットテキストに帰着する全アラインメント」を周辺化します。

```{=latex}
\begin{center}
\begin{tikzpicture}[scale=0.75, font=\scriptsize,
  cell/.style={draw, fill=blue!10, minimum height=8mm, minimum width=8mm, font=\tiny},
  blankcell/.style={draw, fill=gray!20, minimum height=8mm, minimum width=8mm, font=\tiny\bfseries, text=gray!70!black},
  arrow/.style={->, thick, gray!70}
]
  % ===== 上：CNN+RNN の時系列出力（15 フレーム）=====
  \node[font=\bfseries] at (-7, 5.0) {生出力};
  \node[font=\tiny, gray] at (-7, 4.5) {各時刻};

  \foreach \i/\char/\isblank in {0/h/0, 1/h/0, 2/h/0, 3/X/1, 4/X/1, 5/e/0, 6/e/0, 7/l/0, 8/l/0, 9/X/1, 10/l/0, 11/l/0, 12/o/0, 13/X/1, 14/X/1} {
    \pgfmathsetmacro{\xx}{-4.5 + \i * 0.65}
    \ifnum\isblank=1
      \node[blankcell] at (\xx, 4.7) {$\_$};
    \else
      \node[cell] at (\xx, 4.7) {\char};
    \fi
  }
  \node[font=\tiny, anchor=west] at (5.6, 4.7) {15 フレーム};

  % 時刻インデックス
  \foreach \i in {0,1,2,3,4,5,6,7,8,9,10,11,12,13,14} {
    \pgfmathsetmacro{\xx}{-4.5 + \i * 0.65}
    \node[font=\tiny, gray] at (\xx, 4.2) {$t_{\i}$};
  }

  % 矢印
  \draw[arrow] (0.5, 3.8) -- (0.5, 3.0);
  \node[font=\tiny, gray, anchor=west] at (0.7, 3.4) {ステップ 1：連続する同一文字を統合};

  % ===== 中：repeat 統合後 =====
  \node[font=\bfseries] at (-7, 2.5) {統合後};
  \node[font=\tiny, gray] at (-7, 2.0) {repeat 削除};

  \foreach \i/\char/\isblank in {0/h/0, 1/X/1, 2/e/0, 3/l/0, 4/X/1, 5/l/0, 6/o/0, 7/X/1} {
    \pgfmathsetmacro{\xx}{-3.5 + \i * 0.85}
    \ifnum\isblank=1
      \node[blankcell] at (\xx, 2.2) {$\_$};
    \else
      \node[cell] at (\xx, 2.2) {\char};
    \fi
  }

  \draw[arrow] (0.5, 1.5) -- (0.5, 0.7);
  \node[font=\tiny, gray, anchor=west] at (0.7, 1.1) {ステップ 2：blank（\_）を削除};

  % ===== 下：blank 削除後 = 最終テキスト =====
  \node[font=\bfseries] at (-7, 0.2) {最終テキスト};
  \node[font=\tiny, gray] at (-7, -0.3) {ターゲット};

  \foreach \i/\char in {0/h, 1/e, 2/l, 3/l, 4/o} {
    \pgfmathsetmacro{\xx}{-2 + \i * 1.0}
    \node[cell, fill=green!30, minimum width=12mm] at (\xx, -0.1) {\large \char};
  }
  \node[font=\large\bfseries, green!50!black, anchor=west] at (3.5, -0.1) {"hello"};

  % キャプション
  \node[font=\tiny, gray, align=center] at (0, -1.5)
    {CTC は\textbf{15 フレーム → "hello"} に至る全アラインメントの確率を合計\\
     例：\texttt{hhh\_\_ eell\_ llo\_\_} と \texttt{h\_\_h e\_ll\_ l\_oo\_} はどちらも "hello" に帰着\\
     訓練：「ターゲットに帰着する全アラインメント」の周辺化対数尤度を最大化};
\end{tikzpicture}
\end{center}
```

**読み方**（3 段階）：

1. **生出力**（上）：CNN + RNN が 15 時刻の各フレームに「文字 or blank（`_`）」を予測
2. **統合**（中）：連続する同一文字を 1 つに合体——`hhh → h`、`ll → l`
3. **blank 削除**（下）：`_` を消去 → **"hello"**

CTC 損失は、**「ターゲット 'hello' に帰着する全ての 15 フレーム系列」の確率を合計**して訓練。アラインメントは未知でよい。

**CRNN が 2015 年に機能した理由、そして 2026 年現在も大部分の本番 OCR モデルを訓練する理由**。

---

# 3. 現代の end-to-end モデル

| モデル | 特徴 |
|---|---|
| **Donut** (Kim ら 2022) | ViT Encoder + テキスト Decoder。画像を読み**JSON を直接出力**。テキスト検出器なし、レイアウトモジュールなし |
| **TrOCR** | ViT + Transformer Decoder、行レベル OCR |
| **Qwen-VL-OCR / InternVL** | OCR タスクに fine-tune した完全 VLM。**2026 年の複雑文書で最高精度** |
| **PaddleOCR** | DB + CRNN の古典パイプラインの成熟版。**オープンソースの主力**で依然有効 |

end-to-end モデルはデータと計算がより必要だが、**多段階パイプラインの誤差累積を回避**できる。

---

# 4. レイアウト解析と文書理解

構造化文書には**レイアウト検出器**（LayoutLMv3・DocLayNet）が各領域をラベル付け：タイトル・段落・図・表・脚注。読み順は「レイアウト順に領域を巡回・連結」。

書式には **Key-Value 抽出**：

- 視覚豊富文書：Donut
- プレーンスキャン：LayoutLMv3

画像 + 検出テキスト + 位置を受け取り、**構造化キー・値ペア**を予測。

---

# 5. 評価メトリック

| メトリック | 意味 | 本番目標 |
|---|---|---|
| **CER**（Character Error Rate） | Levenshtein 距離 / 参照長 | クリーンスキャンで < 2% |
| **WER** | 単語レベル CER | — |
| **構造化フィールド F1** | `{invoice_total: 42.50}` が正しく出るか | — |
| **JSON 編集距離** | Donut 論文で導入、end-to-end 文書解析用 | — |

---

# Build It — 実装

## CTC 損失と greedy デコーダ

```python
import torch, torch.nn as nn, torch.nn.functional as F

def ctc_loss(log_probs, targets, input_lengths, target_lengths, blank=0):
    """
    log_probs:      (T, N, C) blank をインデックス 0 とする log-softmax
    targets:        (N, S) blank なしの int ターゲット
    input_lengths:  (N,) サンプル別の使用時刻
    target_lengths: (N,) サンプル別ターゲット長
    """
    return F.ctc_loss(log_probs, targets, input_lengths, target_lengths,
                      blank=blank, reduction="mean", zero_infinity=True)

def greedy_ctc_decode(log_probs, blank=0):
    """log_probs: (T, N, C) → blank 削除・重複統合の整数列リスト"""
    preds = log_probs.argmax(dim=-1).transpose(0, 1).cpu().tolist()
    out = []
    for seq in preds:
        decoded, prev = [], None
        for idx in seq:
            if idx != prev and idx != blank:
                decoded.append(idx)
            prev = idx
        out.append(decoded)
    return out
```

`F.ctc_loss` は CuDNN 実装を利用。Greedy デコーダはビームサーチより単純、通常 CER 差 1% 以内。

## Tiny CRNN 認識器

```python
class TinyCRNN(nn.Module):
    def __init__(self, vocab_size=40, hidden=128, feat=32):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, feat, 3, 1, 1), nn.BatchNorm2d(feat), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(feat, feat*2, 3, 1, 1), nn.BatchNorm2d(feat*2), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(feat*2, feat*4, 3, 1, 1), nn.BatchNorm2d(feat*4), nn.ReLU(inplace=True),
            nn.MaxPool2d((2, 1)),
            nn.Conv2d(feat*4, feat*4, 3, 1, 1), nn.BatchNorm2d(feat*4), nn.ReLU(inplace=True),
            nn.MaxPool2d((2, 1)),
        )
        self.rnn = nn.LSTM(feat*4, hidden, bidirectional=True, batch_first=True)
        self.head = nn.Linear(hidden*2, vocab_size)

    def forward(self, x):                                                # (N, 1, H, W)
        f = self.cnn(x)                                                   # (N, C, H', W')
        f = f.mean(dim=2).transpose(1, 2)                                 # (N, W', C)
        h, _ = self.rnn(f)
        return F.log_softmax(self.head(h).transpose(0, 1), dim=-1)        # (W', N, vocab)
```

**固定高さ入力**（CNN が高さを 1 にプール）。幅が CTC の時間次元。

## 合成 OCR データ

```python
import numpy as np

def synthetic_line(text, height=32, char_width=16):
    W = char_width * len(text)
    img = np.ones((height, W), dtype=np.float32)
    for i, c in enumerate(text):
        x = i * char_width
        shade = 0.0 if c.isalnum() else 0.5
        img[6:height - 6, x + 2:x + char_width - 2] = shade
    return img

def build_batch(strings, vocab):
    H = 32
    W = 16 * max(len(s) for s in strings)
    imgs = np.ones((len(strings), 1, H, W), dtype=np.float32)
    targets, target_lengths = [], []
    for i, s in enumerate(strings):
        imgs[i, 0, :, :16*len(s)] = synthetic_line(s)
        ids = [vocab.index(c) for c in s]
        targets.extend(ids)
        target_lengths.append(len(ids))
    return torch.from_numpy(imgs), torch.tensor(targets), torch.tensor(target_lengths)

vocab = ["_"] + list("0123456789abcdefghijklmnopqrstuvwxyz")
imgs, targets, lengths = build_batch(["hello", "world"], vocab)
print(imgs.shape, targets.shape, lengths.tolist())
```

実 OCR データはフォント・ノイズ・回転・ぼかし・色を加えるが、**パイプラインは同じ**。

## 訓練ループ

```python
model = TinyCRNN(vocab_size=len(vocab))
opt = torch.optim.Adam(model.parameters(), lr=1e-3)

for step in range(200):
    strings = ["abc" + str(step % 10)] * 4 + ["xyz" + str((step + 1) % 10)] * 4
    imgs, targets, target_lens = build_batch(strings, vocab)
    log_probs = model(imgs)                                              # (W', 8, vocab)
    input_lens = torch.full((8,), log_probs.size(0), dtype=torch.long)
    loss = ctc_loss(log_probs, targets, input_lens, target_lens, blank=0)
    opt.zero_grad(); loss.backward(); opt.step()
```

合成データで損失が約 3 → 0.2 まで 200 ステップで下がる。

---

# Use It — 本番ライブラリ

3 つの本番パス：

| ツール | 特徴 |
|---|---|
| **PaddleOCR** | 成熟・高速・多言語。1 行：`paddleocr.PaddleOCR(lang="en").ocr(image_path)` |
| **EasyOCR** | Python ネイティブ、多言語、PyTorch バックボーン |
| **Tesseract** | 古典、旧スキャン文書でモデルが苦戦するとき今も有用 |

end-to-end 文書解析には Donut か VLM：

```python
from transformers import DonutProcessor, VisionEncoderDecoderModel

processor = DonutProcessor.from_pretrained("naver-clova-ix/donut-base-finetuned-cord-v2")
model     = VisionEncoderDecoderModel.from_pretrained("naver-clova-ix/donut-base-finetuned-cord-v2")
```

**繰り返し構造**のあるレシート・請求書・書式には Donut を fine-tune。**任意文書や推論を伴う OCR** には Qwen-VL-OCR のような VLM が 2026 年のデフォルト。

---

# AIとのつながり

| 概念 | どこで使われるか |
|---|---|
| CTC | 音声認識（DeepSpeech・Whisper の前身）、OCR、手書き認識 |
| CRNN | 古典 OCR、license plate 認識、産業検査 |
| Donut / TrOCR | end-to-end 文書 AI、レシート/請求書処理 |
| LayoutLMv3 | KYC・契約解析・帳票自動化 |
| VLM-OCR | Qwen-VL・GPT-4V を OCR タスクに活用 |
| Greedy / Beam デコード | あらゆる系列モデル（NMT・音声・OCR）共通 |
| 編集距離評価 | 全テキスト生成タスクの評価 |

---

# 演習

1. **(易)** TinyCRNN を 5 桁ランダム数字列で 500 ステップ訓練、保留集合で CER を報告。
2. **(中)** Greedy デコードをビームサーチ（beam_width=5）に置換、CER 差を報告。ビームサーチが勝つ入力は？
3. **(難)** 20 枚のレシートに PaddleOCR を適用、行アイテムを抽出、`{item_name, price}` ペアを手動ラベル真値と比較して F1 を計算。

---

# 用語集

| 用語 | よく言われる説明 | 本当の意味 |
|---|---|---|
| OCR | 「画素から文字」 | 画像領域を文字列に変換 |
| CTC | 「アラインメントなし損失」 | 各時刻ラベルなしで系列モデルを訓練、アラインメントを周辺化 |
| CRNN | 「古典 OCR」 | Conv 特徴 + BiLSTM + CTC、2015 ベースラインで今も本番現役 |
| Donut | 「end-to-end OCR」 | ViT Encoder + テキスト Decoder、画像から JSON 直接出力 |
| レイアウト解析 | 「領域を見つける」 | 文書のタイトル・表・図・段落領域を検出ラベル付け |
| 読み順 | 「テキスト系列化」 | 認識領域を文に並べる順序、ラテンは自明、混合レイアウトは非自明 |
| CER / WER | 「誤り率」 | Levenshtein 距離 / 参照長、文字または単語単位 |
| VLM-OCR | 「読む LLM」 | OCR に訓練/プロンプトされた VLM、複雑文書の現代 SOTA |

---

# さらに学ぶ

- Shi et al. (2015): [CRNN](https://arxiv.org/abs/1507.05717) — 原典 CNN+RNN+CTC アーキテクチャ
- Graves et al. (2006): [CTC 原論文](https://www.cs.toronto.edu/~graves/icml_2006.pdf) — アルゴリズムが密に詰まった原典
- Kim et al. (2022): [Donut](https://arxiv.org/abs/2111.15664) — OCR-free 文書理解 Transformer
- [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR) — オープンソース本番 OCR スタック
