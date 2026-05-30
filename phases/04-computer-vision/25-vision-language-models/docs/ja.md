---
title: "Vision-Language Models — ViT-MLP-LLM パターン"
subtitle: "Vision Encoder が画像をトークンに変換、MLP Projector がそれを LLM の埋め込み空間にマップ、LLM が残りをやる。このパターン——ViT-MLP-LLM——が 2026 年の全本番 VLM"
author: "AI Engineering from Scratch — Phase 4 / Lesson 25"
lang: ja
---

# はじめに — CLIP の次にあるもの

**CLIP（Phase 4 Lesson 18）**は画像とテキストの共有埋め込み空間を提供し、ゼロショット分類と検索には十分です。しかし「この画像に赤い車は何台ある？」には答えられない——CLIP はテキストを生成せず、類似度をスコアリングするだけ。

**Vision-Language Models (VLMs)**——Qwen3-VL・InternVL3.5・LLaVA-Next・GLM-4.6V——は **CLIP 系画像エンコーダをフル言語モデルにボルト止め**しました。モデルは画像 + 質問を見て、答えを生成。**2026 年現在、オープンソース VLM は MMMU・MMBench・DocVQA・ChartQA・MathVista・OSWorld で GPT-5 と Gemini-2.5-Pro と肩を並べるか上回る**。

**3 部品の組み合わせ**（ViT、Projector、LLM）が標準。モデル間の違いは「どの ViT・どの Projector・どの LLM・訓練データ・アラインメントレシピ」。**パターンを理解すれば、どの部品の差し替えも機械的**。

ゴールは次の4つです。

- **ViT-MLP-LLM アーキテクチャ**を述べ、3 部品それぞれの貢献を説明
- Qwen3-VL・InternVL3.5・LLaVA-Next・GLM-4.6V をパラメータ・コンテキスト長・ベンチマークで比較
- **DeepStack**：複数層 ViT 特徴が単一最終層より vision-language アラインメントを締める理由
- 本番での VLM ハルシネーションを **Cross-Modal Error Rate (CMER)** で測定、シグナルで行動

---

# 1. ViT-MLP-LLM アーキテクチャ

```{=latex}
\begin{center}
\begin{tikzpicture}[scale=0.7, font=\scriptsize,
  imgbox/.style={draw, rounded corners=1pt, fill=blue!10, minimum height=8mm, minimum width=18mm, font=\tiny, align=center},
  module/.style={draw, rounded corners=2pt, minimum height=11mm, minimum width=22mm, font=\scriptsize\bfseries, align=center},
  tokbox/.style={draw, fill=gray!10, minimum height=6mm, minimum width=10mm, font=\tiny},
  imgtok/.style={tokbox, fill=blue!20},
  txttok/.style={tokbox, fill=orange!20}
]
  % ===== 上段：画像入力 =====
  \node[imgbox] (img) at (-7, 5) {画像\\$H \times W \times 3$};

  \node[module, fill=blue!25] (vit) at (-3.5, 5) {Vision Encoder\\\tiny ViT / CLIP-L\\\tiny SigLIP / DINOv3};
  \draw[->, thick] (img) -- (vit);

  % 画像トークン（ViT 出力）
  \node[font=\tiny] at (0.5, 6.0) {画像トークン};
  \foreach \i in {0,1,2,3} {
    \pgfmathsetmacro{\xx}{-0.3 + \i * 0.7}
    \node[imgtok] at (\xx, 5) {};
  }
  \node[font=\tiny] at (2.8, 5) {$\cdots$};
  \node[imgtok] at (3.4, 5) {};
  \node[font=\tiny] at (1.5, 4.4) {$(N, d_{\text{vit}})$};
  \draw[->, thick] (vit) -- (-0.6, 5);

  \node[module, fill=orange!25] (proj) at (5.5, 5) {Projector\\\tiny 2-4 層 MLP\\\tiny or Q-former};
  \draw[->, thick] (3.7, 5) -- (proj);

  % LLM 空間の画像トークン
  \node[font=\tiny] at (9.0, 6.0) {LLM 空間トークン};
  \foreach \i in {0,1,2,3} {
    \pgfmathsetmacro{\xx}{8.2 + \i * 0.7}
    \node[imgtok, fill=blue!30] at (\xx, 5) {};
  }
  \node[font=\tiny] at (11.0, 5) {$\cdots$};
  \node[font=\tiny] at (9.5, 4.4) {$(N, d_{\text{llm}})$};
  \draw[->, thick] (proj) -- (7.9, 5);

  % ===== 中段：テキスト入力 =====
  \node[imgbox, fill=orange!10] (txt) at (-7, 2) {テキストプロンプト\\\tiny "What is this?"};

  \node[module, fill=orange!20] (tok) at (-3.5, 2) {LLM Tokenizer\\\& Embedding};
  \draw[->, thick] (txt) -- (tok);

  % テキストトークン
  \foreach \i in {0,1,2,3} {
    \pgfmathsetmacro{\xx}{0.0 + \i * 0.7}
    \node[txttok] at (\xx, 2) {};
  }
  \node[font=\tiny] at (1.5, 1.4) {$(M, d_{\text{llm}})$};
  \draw[->, thick] (tok) -- (-0.3, 2);

  % ===== 結合 =====
  \node[font=\bfseries] at (4.5, 0) {Interleave / Concat（画像トークンを `<image>` 位置で置換）};

  \node[imgtok, fill=blue!30] at (1.5, -1) {};
  \node[imgtok, fill=blue!30] at (2.1, -1) {};
  \node[txttok] at (2.7, -1) {};
  \node[txttok] at (3.3, -1) {};
  \node[imgtok, fill=blue!30] at (3.9, -1) {};
  \node[txttok] at (4.5, -1) {};
  \node[txttok] at (5.1, -1) {};
  \node[txttok] at (5.7, -1) {};
  \node[font=\tiny] at (6.5, -1) {$\cdots$};

  \draw[->, thick] (10.5, 5) -- (10.5, -1) -- (6.8, -1);
  \draw[->, thick] (2.5, 1.6) -- (2.5, -0.6);

  % ===== LLM =====
  \node[module, fill=green!20, minimum width=40mm] (llm) at (4.5, -2.5)
    {Decoder LLM\\\tiny Qwen3 / Llama / Mistral / GLM};
  \draw[->, thick] (4.5, -1.4) -- (llm);

  \node[imgbox, fill=green!15, minimum width=30mm] (out) at (4.5, -4.0) {テキスト答え};
  \draw[->, thick] (llm) -- (out);

  % キャプション
  \node[font=\tiny, gray, align=center] at (1, -5.0)
    {ViT は\textbf{ほぼ凍結}、LLM も\textbf{ほぼ凍結}、Projector が主な学習可能部品\\
     本番 VLM の全モデルがこのパターンを共有};
\end{tikzpicture}
\end{center}
```

**読み方**（3 部品 + 結合）：

1. **画像** $H \times W \times 3$ → **Vision Encoder**（ViT/CLIP-L/SigLIP/DINOv3）→ 画像トークン $(N, d_{\text{vit}})$
2. **Projector**（2-4 層 MLP or Q-former）→ LLM 埋め込み次元に変換 $(N, d_{\text{llm}})$
3. **テキストプロンプト** → LLM Tokenizer + Embedding → テキストトークン $(M, d_{\text{llm}})$
4. **結合**：画像トークンを `<image>` プレースホルダ位置で置換、または interleave
5. **Decoder LLM**（Qwen3/Llama/Mistral/GLM）→ テキスト答え生成

**全 3 部品が原理的には訓練可能**。実用では **Vision Encoder と LLM はほぼ凍結、Projector のみ訓練**——数十億パラメータ分の信号を安価に得る。

---

# 2. DeepStack — 多層 ViT 特徴

素朴な Projection は **ViT の最終層のみ**を使用。**DeepStack（Qwen3-VL）**は**複数の ViT 深さから特徴をサンプル**して積み重ねる。

- **深い層**：高レベル意味（「何があるか」）
- **浅い層**：細粒度の空間・テクスチャ情報（「どこに正確に」）

両方を LLM に入れることで**「何があるか」と「どこか」のギャップを埋める**——空間的グラウンディングが改善。

---

# 3. 3 段階訓練

| 段階 | 内容 | 凍結 |
|---|---|---|
| **アラインメント** | 画像-キャプションペアで Projector のみ訓練。視覚空間を言語空間にマップする方法を教える | ViT + LLM 凍結 |
| **事前学習** | 大規模 interleaved 画像-テキスト（5 億+ ペア）で全部訓練。視覚知識を構築 | 全部解凍 |
| **指示チューニング** | キュレートされた (画像, 質問, 答え) で fine-tune。会話的振る舞いとタスク形式を教える | 全部解凍 |

**ほとんどの LoRA fine-tune は段階 3 を小規模ラベル付きデータでターゲット**にする。

---

# 4. 2026 年初頭のモデル比較

| モデル | パラメータ | Vision Encoder | LLM | Context | 強み |
|---|---|---|---|---|---|
| **Qwen3-VL-235B-A22B** (MoE) | 235B (22B active) | カスタム ViT + DeepStack | Qwen3 | 256K | 汎用 SOTA、GUI エージェント |
| **Qwen3-VL-30B-A3B** (MoE) | 30B (3B active) | カスタム ViT + DeepStack | Qwen3 | 256K | より小さな MoE 代替 |
| **Qwen3-VL-8B** (dense) | 8B | カスタム ViT | Qwen3 | 128K | 本番 dense デフォルト |
| **InternVL3.5-38B** | 38B | InternViT-6B | Qwen3 + GPT-OSS | 128K | 強い MMBench / MMVet |
| **InternVL3.5-241B-A28B** | 241B (28B active) | InternViT-6B | Qwen3 | 128K | GPT-4o と競合 |
| **LLaVA-Next 72B** | 72B | SigLIP | Llama-3 | 32K | オープン、fine-tune 容易 |
| **GLM-4.6V** | ~70B | カスタム | GLM | 64K | オープンソース、強い OCR |
| **MiniCPM-V-2.6** | 8B | SigLIP | MiniCPM | 32K | エッジ向き |

---

# 5. Visual Agents — GUI を操作する VLM

Qwen3-VL-235B が **OSWorld**（デスクトップ・モバイル・Web の GUI を操作する visual agent ベンチマーク）でトップ性能。
**モデルがスクリーンショットを見て UI を理解、アクション**（クリック・タイプ・スクロール）を出力。
ツールと組み合わせて**一般的なデスクトップタスクのループを閉じる**。**2026 年の "AI PC" デモのほとんどがこれを裏で動かす**。

## エージェンティック能力 + RoPE 変種

VLM は**動画の中でフレームがいつのものか**を知る必要がある。Qwen3-VL は **T-RoPE**（時間 rotary position embedding）から**テキストベース時間アラインメント**へ進化——明示的なタイムスタンプテキストトークンを動画フレームと交互配置。
モデルは `<timestamp 00:32>` フレーム、プロンプト と読み、時間関係を推論できる。

---

# 6. アラインメント問題 — ハルシネーションの計測

クロールされたデータセットの **12% の画像-テキストペア**は、画像に完全には根拠を持たない説明を含む。これで訓練された VLM は**静かにハルシネーションを学ぶ**——物体捏造、数字誤読、関係発明。**本番で支配的な失敗モード**。

Skywork.ai が **Cross-Modal Error Rate (CMER)** を導入：

$$
\text{CMER} = \frac{|\{出力 : \text{text confidence} > \tau_c \text{ かつ } \text{image-text sim} < \tau_s\}|}{|\text{全出力}|}
$$

**高 CMER = モデルが画像に根拠のないことを自信を持って言っている**。CMER を本番 KPI として監視・対処で**ハルシネーション率を約 35% 削減**。
コツは「モデルを直す」ではなく**「高 CMER 出力を人間レビューにルーティング」**。

---

# 7. LoRA / QLoRA で fine-tune

**70B VLM の完全 fine-tune はほとんどのチームに手が届かない**。LoRA（rank 16-64）を attention + Projector 層に、または QLoRA で 4 ビットベース重みなら、**A100 / H100 1 枚に収まる**。

**コスト**：5,000-50,000 サンプル、$100-$5,000 の計算、2-10 時間訓練。

---

# 8. 空間推論は依然弱い

現代の VLM は空間推論ベンチマーク（上下・左右・カウント・距離）で **50-60%**——人間以下。
**「どの物体が他の上にあるか」に依存するユースケースは入念に検証**。汎用 VLM の代替案：

- 専門化された **キーポイント / 姿勢推定器**
- **深度モデル**
- **検出モデル + ボックス幾何の後処理**

---

# Build It — 実装

## Projector — 最も訓練する部品

```python
import torch, torch.nn as nn

class Projector(nn.Module):
    def __init__(self, vit_dim=768, llm_dim=4096, hidden=4096):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(vit_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, llm_dim),
        )
    def forward(self, x):
        return self.net(x)
```

入力 `(N_patches, d_vit)` → 出力 `(N_patches, d_llm)`。**LLM は出力行を単なるトークンとして扱う**。

## End-to-End VLM スケルトン

```python
class MinimalVLM(nn.Module):
    def __init__(self, vit, projector, llm, image_token_id):
        super().__init__()
        self.vit = vit
        self.projector = projector
        self.llm = llm
        self.image_token_id = image_token_id                              # テキスト中のプレースホルダ

    def forward(self, image, input_ids, attention_mask):
        # 1. 視覚特徴
        vision_tokens = self.vit(image)                                   # (B, N, d_vit)
        vision_embeds = self.projector(vision_tokens)                     # (B, N, d_llm)

        # 2. テキスト埋め込み
        text_embeds = self.llm.get_input_embeddings()(input_ids)          # (B, M, d_llm)

        # 3. 画像プレースホルダトークンを視覚埋め込みで置換
        merged = self._merge(text_embeds, vision_embeds, input_ids)

        # 4. LLM 実行
        return self.llm(inputs_embeds=merged, attention_mask=attention_mask)

    def _merge(self, text_embeds, vision_embeds, input_ids):
        out = text_embeds.clone()
        expected = vision_embeds.size(1)
        for b in range(input_ids.size(0)):
            positions = (input_ids[b] == self.image_token_id).nonzero(as_tuple=True)[0]
            if len(positions) != expected:
                raise ValueError(
                    f"batch item {b}: {len(positions)} image tokens vs {expected} expected.")
            out[b, positions] = vision_embeds[b]
        return out
```

**`<image>` プレースホルダトークンを実画像埋め込みで置換**——LLaVA・Qwen-VL・InternVL と同じパターン。

## CMER 計算 — 軽量実行時チェック

```python
import torch.nn.functional as F

def cross_modal_error_rate(image_emb, text_emb, text_confidence,
                            sim_threshold=0.25, conf_threshold=0.8):
    """
    image_emb, text_emb: 画像と生成テキストの埋め込み
    text_confidence:     [0, 1] のトークン別平均確率
    Returns:             高信頼度かつ低 image-text アラインメント出力の割合
    """
    image_emb = F.normalize(image_emb, dim=-1)
    text_emb  = F.normalize(text_emb, dim=-1)
    sim = (image_emb * text_emb).sum(dim=-1)                              # cosine 類似度
    high_conf_low_sim = (text_confidence > conf_threshold) & (sim < sim_threshold)
    return high_conf_low_sim.float().mean().item()
```

**CMER を本番 KPI** として：エンドポイント別・プロンプトタイプ別・顧客別で監視。**CMER 上昇 = ある入力分布でハルシネーションが始まったサイン**。

## Toy VLM 分類器

```python
class ToyVLM(nn.Module):
    def __init__(self, vit_dim=32, llm_dim=64, num_classes=5):
        super().__init__()
        self.projector = Projector(vit_dim, llm_dim, hidden=64)
        self.head = nn.Linear(llm_dim, num_classes)
    def forward(self, vision_tokens):
        projected = self.projector(vision_tokens)
        pooled = projected.mean(dim=1)
        return self.head(pooled)
```

合成 (特徴, クラス) ペアで 200 ステップ未満で fit——**Projector パターンが動くことを示すには十分**。

---

# Use It — 3 つの本番経路

| 経路 | 内容 |
|---|---|
| **ホステッド API** | OpenAI Vision・Anthropic Claude Vision・Google Gemini Vision。インフラゼロ、ベンダリスク |
| **オープンソース自前ホスト** | Qwen3-VL / InternVL3.5 を `transformers` + `vllm` で。完全制御、初期工数高 |
| **ドメイン fine-tune** | Qwen2.5-VL-7B / LLaVA-1.6-7B をロード、5k-50k カスタム例で LoRA、`vllm` / `TGI` で配信 |

## Qwen3-VL を `transformers` で

```python
from transformers import AutoProcessor, AutoModelForVision2Seq
import torch
from PIL import Image

model_id = "Qwen/Qwen3-VL-8B-Instruct"
processor = AutoProcessor.from_pretrained(model_id)
model = AutoModelForVision2Seq.from_pretrained(model_id, torch_dtype=torch.bfloat16, device_map="auto")

messages = [{
    "role": "user",
    "content": [
        {"type": "image", "image": Image.open("plot.png")},
        {"type": "text",  "text": "What does this chart show?"},
    ],
}]
inputs = processor.apply_chat_template(messages, add_generation_prompt=True,
                                        tokenize=True, return_dict=True,
                                        return_tensors="pt").to("cuda")
generated = model.generate(**inputs, max_new_tokens=256)
answer = processor.decode(generated[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
```

`apply_chat_template` が `<image>` プレースホルダのトークン化を隠す——**モデルが内部で merge を処理**。

---

# AIとのつながり

| 概念 | どこで使われるか |
|---|---|
| ViT-MLP-LLM | 全 2026 VLM、画像 + テキスト基盤 |
| Projector | LoRA fine-tune のターゲット、ドメイン適応の鍵 |
| DeepStack | Qwen3-VL の差別化、空間グラウンディング |
| `<image>` プレースホルダ | LLaVA から始まる伝統、全モダリティに拡張可能 |
| CMER | 本番ハルシネーション監視 |
| Visual Agent | AI PC・モバイルエージェント・GUI 自動化 |
| Q-former | BLIP-2、固定数視覚トークン |
| 3 段階訓練 | 全 VLM 訓練パイプラインの標準 |

---

# 演習

1. **(易)** 3 プロンプト（「これは何？」「物体を数えて」「シーンを説明」）を任意のオープン VLM で 5 画像に実行。手動で「正解 / 部分正解 / 幻覚」採点。**第一線の CMER 風レート**を計算。
2. **(中)** Qwen2.5-VL-3B または LLaVA-1.6-7B を **LoRA（rank 16）**で対象ドメインの 500 画像 + キャプションで fine-tune。ゼロショット vs fine-tune の MMBench 風精度を比較。
3. **(難)** VLM の画像エンコーダをデフォルト SigLIP/CLIP から **DINOv3** に置換。Projector のみ再訓練（LLM・DINOv3 凍結）。**密予測タスク**（カウント・空間推論）の改善を測定。

---

# 用語集

| 用語 | よく言われる説明 | 本当の意味 |
|---|---|---|
| ViT-MLP-LLM | 「VLM パターン」 | Vision Encoder + Projector + LLM、全 2026 VLM |
| Projector | 「橋」 | Vision トークンを LLM 埋め込み空間にマップする 2-4 層 MLP（または Q-former） |
| DeepStack | 「Qwen3-VL の特徴トリック」 | 最終層のみでなく複数層 ViT 特徴を積む |
| 画像トークン | 「`<image>` プレースホルダ」 | テキストストリーム中の特殊トークン、投影された視覚埋め込みで置換 |
| CMER | 「ハルシネーション KPI」 | Cross-Modal Error Rate、テキスト信頼度高 & 画像-テキスト類似度低で高 |
| Visual Agent | 「クリックする VLM」 | GUI を操作する VLM（OSWorld・モバイル・Web）、ツール呼び出し付き |
| Q-former | 「固定数トークン橋」 | BLIP-2 風 Projector、固定数の視覚クエリトークンを生成 |
| アラインメント / 事前学習 / 指示チューニング | 「3 段階」 | 標準 VLM 訓練パイプライン |

---

# さらに学ぶ

- [Qwen3-VL Technical Report (arXiv 2511.21631)](https://arxiv.org/abs/2511.21631)
- [InternVL3.5 (arXiv 2508.18265)](https://arxiv.org/html/2508.18265v1)
- [LLaVA-Next シリーズ](https://llava-vl.github.io/blog/2024-05-10-llava-next-stronger-llms/)
- [BentoML: Best Open-Source VLMs 2026](https://www.bentoml.com/blog/multimodal-ai-a-guide-to-open-source-vision-language-models)
- [MMMU ベンチマーク](https://mmmu-benchmark.github.io/)
- [VLMs in manufacturing](https://www.roboticstomorrow.com/story/2026/03/when-machines-learn-to-see-like-experts-the-rise-of-vision-language-models-in-manufacturing/26335/)
