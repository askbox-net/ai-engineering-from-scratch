---
title: "世界モデルと動画拡散"
subtitle: "シーンの次の数秒を予測する動画モデルは「世界シミュレータ」。予測を行動で条件付ければ「学習されたゲームエンジン」"
author: "AI Engineering from Scratch — Phase 4 / Lesson 28"
lang: ja
---

# はじめに — Phase 4 を締めくくる「全体像」

**動画生成と世界モデリングは 2026 年に収束**しました。一貫した 1 分動画を生成できるモデルは、ある意味で**世界の動き方を学んだ**——物体恒常性・重力・因果関係・スタイル。**予測を行動で条件付ければ**、動画モデルは**ゲームエンジン・運転シミュレータ・ロボティクス環境を置換できる学習可能シミュレータ**になる。

賭け金は具体的：

- **Genie 3** が**単一画像からプレイ可能環境**を生成
- **Runway GWM-1 Worlds** が**無限に探索可能なシーン**を合成
- **Sora 2** が**音声同期 + 物理モデリング**の 1 分動画を生成
- **NVIDIA Cosmos-Drive / Wayve Gaia-2 / Tesla DrivingWorld** が**自動運転訓練データ**用のリアルな運転動画を生成

**世界モデルパラダイムが静かにロボティクスの sim-to-real を引き継いでいる**。本レッスンは Phase 4 の「大局」レッスン——画像生成・動画理解・エージェント推論を、支配的研究が向かうアーキテクチャパターンに繋ぐ。

ゴールは次の4つです。

- 純粋動画生成（Sora 2）と**行動条件付き世界モデル**（Genie 3・DreamerV3）の違い
- **動画 DiT**：時空パッチ、3D 位置エンコーディング、$(T, H, W)$ トークン全体での joint attention
- 世界モデルがロボティクスにどう繋がるか：**VLM 計画 → 動画モデル シミュレーション → 逆動力学が行動を出す**
- Sora 2 / Genie 3 / Runway GWM-1 / Wan-Video / HunyuanVideo をユースケース別に選択

---

# 1. 3 つの世界モデリングファミリー

| ファミリー | 内容 | 例 |
|---|---|---|
| **純粋動画生成** | テキスト/画像プロンプトで条件付け、ロールアウト中の操舵不可 | **Sora 2** |
| **行動条件付き世界モデル** | 観測動画から潜在行動を推論、将来フレーム予測を行動で条件付け、インタラクティブ | **Genie 3・GWM-1 Worlds・Mirage / Magica** |
| **RL 用世界モデル** | 潜在空間で明示的行動条件付け、報酬信号で訓練、サンプル効率的 RL に有用 | **DreamerV3** |

---

# 2. ロボティクススタック — VLM + 動画モデル + 逆動力学

```{=latex}
\begin{center}
\begin{tikzpicture}[scale=0.85, font=\scriptsize,
  stagebox/.style={draw, rounded corners=3pt, minimum height=14mm, minimum width=32mm, font=\scriptsize\bfseries, align=center},
  arrow/.style={->, very thick}
]
  % 4 ステージを円形に配置
  \node[stagebox, fill=blue!20] (vlm) at (-5, 2)
    {1. VLM\\\tiny Qwen3-VL / GPT-5V\\\tiny ゴール → 高レベル計画};

  \node[stagebox, fill=orange!20] (video) at (5, 2)
    {2. 動画世界モデル\\\tiny Genie 3 / Cosmos\\\tiny 計画 → 想像ロールアウト};

  \node[stagebox, fill=green!20] (idm) at (5, -2)
    {3. 逆動力学モデル\\\tiny IDM\\\tiny ロールアウト → 低レベル行動};

  \node[stagebox, fill=red!20] (exec) at (-5, -2)
    {4. ロボット実行\\\tiny アクチュエータ\\\tiny 行動 → 観測};

  % 矢印（時計回り）
  \draw[arrow] (vlm) -- node[above, font=\tiny]{言語ゴール} (video);
  \draw[arrow] (video) -- node[right, font=\tiny]{想像フレーム} (idm);
  \draw[arrow] (idm) -- node[below, font=\tiny]{モーター指令} (exec);
  \draw[arrow] (exec) -- node[left, font=\tiny]{新観測（カメラ）} (vlm);

  % 中央の説明
  \node[font=\bfseries, align=center] at (0, 0.5)
    {Imagination Loop};
  \node[font=\tiny, gray, align=center] at (0, -0.3)
    {世界モデルが想像、\\逆動力学が閉ループ};

  % 入力ゴール
  \node[font=\tiny, anchor=east] at (-7.5, 2) {ゴール:};
  \node[font=\tiny, anchor=east, align=right] at (-7.5, 1.5) {"赤いカップを\\取って"};
  \draw[arrow, gray] (-7.5, 2) -- (vlm.west);

  % キャプション
  \node[font=\tiny, gray, align=center] at (0, -4.0)
    {報酬整形とサンプル重い RL を置換 \quad 世界モデルが「想像」を担当、逆動力学が「動作」を閉じる\\
     Genie Envisioner はこの構造の一例、多くの研究グループが同じ形へ収束};
\end{tikzpicture}
\end{center}
```

**読み方**（4 ステージのループ）：

1. **VLM**（Qwen3-VL・GPT-5V）が言語ゴール「赤いカップを取って」を解析、**高レベル計画**を立案
2. **動画世界モデル**（Genie 3・Cosmos）が各行動の実行結果がどう見えるかをシミュレート——**想像ロールアウト**を予測
3. **逆動力学モデル（IDM）**がロールアウトから**具体的モーター指令**を抽出
4. **ロボット実行** → 新観測（カメラ）→ ステップ 1 に戻る

**報酬整形とサンプル重い RL を置換**：世界モデルが「想像」を担当、逆動力学が「動作」を閉じる。

---

# 3. 動画 DiT アーキテクチャ

```
動画潜在：           (C, T, H, W)
空間パッチ化：       フレームあたり $P_h \times P_w$ パッチのグリッド
時間パッチ化：       $P_t$ フレームを 1 時間パッチにグループ化
結果トークン：       $(T / P_t) \times (H / P_h) \times (W / P_w)$ トークン
```

位置エンコーディングは **3D**：$(t, h, w)$ 座標ごとの rotary または学習埋め込み。

## Attention 戦略

| パターン | 計算量 | 用途 |
|---|---|---|
| **Full joint** | $O(N^2)$ で $N = THW$ 個のトークン。長動画では計算量爆発 | 短いクリップのみ |
| **Divided** | 時間 attention（同空間位置間、$T^2$）+ 空間 attention（同時刻間、$(HW)^2$）の交互 | **TimeSformer、ほとんどの動画 DiT** |
| **Window** | $(t, h, w)$ の局所窓 | Video Swin |

**2026 年の全動画拡散モデルがこの 3 パターンのいずれか + AdaLN 条件付け（Lesson 23）+ Rectified Flow**。

---

# 4. 行動条件付け — 潜在行動モデル

**Genie** は**フレーム間の行動を判別的に予測**する Encoder で**フレームごとの潜在行動**を学習。Decoder は推論された潜在行動で条件付け（明示的キーボードキーではない）。**推論時に潜在行動を指定**（または新規プライアからサンプル）→ モデルがその行動と一貫した次フレームを生成。

**Sora は行動インターフェースを完全に省略**。Decoder は過去の時空トークンから次の時空トークンを予測。プロンプトが開始を条件付け、**生成中の操舵なし**。

---

# 5. 物理的妥当性

**Sora 2 の 2026 年リリース**は明示的に**物理的妥当性**を宣伝：重量・バランス・**物体恒常性**・原因と結果。チーム手動評価で測定、**Sora 1 比で「落とされた物体・キャラクター衝突・意図的失敗（飛び損ね）」が目視で改善**。

**妥当性は依然支配的失敗モード**。2024-2025 年の「人がスパゲッティを食べる」「グラスから飲む」動画はモデルの永続的物体表現の欠如を露呈。2026 年モデル（Sora 2・Runway Gen-5・HunyuanVideo）はこれを削減するが排除はしていない。

---

# 6. 自動運転世界モデル

軌跡・バウンディングボックス・ナビゲーションマップで条件付けた**リアル道路シーン生成**。

| モデル | 提供元 | 用途 |
|---|---|---|
| **Cosmos-Drive-Dreams** | NVIDIA | RL 訓練用の数分間運転動画 |
| **Gaia-2** | Wayve | ポリシー評価用の軌跡条件付きシーン合成 |
| **DrivingWorld** | Tesla | 多様な天候・時刻・交通状況のシミュレーション |
| **Vista** | ByteDance | リアクティブ運転シーン合成 |

**コーナーケース**（夜間歩行者飛び出し・凍結交差点・珍しい車両）の収集に必要な**数百万マイル運転を置換**。

---

# 7. 評価

| メトリック | 内容 |
|---|---|
| **視覚品質** | FVD（Fréchet Video Distance）、ユーザ調査 |
| **プロンプト整合** | フレームごと CLIPScore、VQA 風評価 |
| **物理的妥当性** | ベンチマークスイートでの手動評価（Sora 2 内部ベンチ・VBench） |
| **制御性**（インタラクティブ用） | 行動 → 観測の一貫性、過去状態への復帰可否 |

---

# 8. 2026 年のモデル一覧

| モデル | 用途 | 出力 | ライセンス |
|---|---|---|---|
| **Sora 2** | text-to-video + 音声 | 1 分 1080p + 音声 | API のみ |
| **Runway Gen-5** | text/image-to-video | 10s クリップ | API |
| **Runway GWM-1 Worlds** | インタラクティブ世界 | 無限 3D ロールアウト | API |
| **Genie 3** | 画像からインタラクティブ世界 | プレイ可能フレーム | 研究プレビュー |
| **Wan-Video 2.1** | オープン text-to-video | 高品質クリップ | 非商用 |
| **HunyuanVideo** | オープン text-to-video | 10s クリップ | 寛容 |
| **Cosmos / Cosmos-Drive** | 自動運転シム | 運転シーン | NVIDIA オープン |
| **Magica / Mirage 2** | AI ネイティブゲームエンジン | 改変可能世界 | 製品 |

---

# Build It — 動画 DiT を構築

## 3D パッチ化

```python
import torch, torch.nn as nn

class VideoPatch3D(nn.Module):
    def __init__(self, in_channels=4, dim=64, patch_t=2, patch_h=2, patch_w=2):
        super().__init__()
        self.proj = nn.Conv3d(
            in_channels, dim,
            kernel_size=(patch_t, patch_h, patch_w),
            stride=(patch_t, patch_h, patch_w),
        )
        self.patch_t, self.patch_h, self.patch_w = patch_t, patch_h, patch_w

    def forward(self, x):                                                # (N, C, T, H, W)
        x = self.proj(x)
        n, c, t, h, w = x.shape
        tokens = x.reshape(n, c, t * h * w).transpose(1, 2)
        return tokens, (t, h, w)
```

**ストライド = カーネルの 3D Conv** が時空パッチ化器として機能。$(T, H, W) \to (T/2, H/2, W/2)$ トークングリッド。

## 3D RoPE 位置エンコーディング

```python
def rope_3d(tokens, t_dim, h_dim, w_dim, grid):
    """tokens: (N, T*H*W, D), grid: (T, H, W), t_dim+h_dim+w_dim = D"""
    T, H, W = grid
    n, seq, d = tokens.shape
    assert t_dim + h_dim + w_dim == d
    t_idx = torch.arange(T, device=tokens.device).repeat_interleave(H * W)
    h_idx = torch.arange(H, device=tokens.device).repeat_interleave(W).repeat(T)
    w_idx = torch.arange(W, device=tokens.device).repeat(T * H)
    freqs_t = torch.exp(-torch.log(torch.tensor(10000.0))
                          * torch.arange(t_dim // 2, device=tokens.device) / (t_dim // 2))
    freqs_h = torch.exp(-torch.log(torch.tensor(10000.0))
                          * torch.arange(h_dim // 2, device=tokens.device) / (h_dim // 2))
    freqs_w = torch.exp(-torch.log(torch.tensor(10000.0))
                          * torch.arange(w_dim // 2, device=tokens.device) / (w_dim // 2))
    emb_t = torch.cat([torch.sin(t_idx[:, None] * freqs_t),
                       torch.cos(t_idx[:, None] * freqs_t)], dim=-1)
    emb_h = torch.cat([torch.sin(h_idx[:, None] * freqs_h),
                       torch.cos(h_idx[:, None] * freqs_h)], dim=-1)
    emb_w = torch.cat([torch.sin(w_idx[:, None] * freqs_w),
                       torch.cos(w_idx[:, None] * freqs_w)], dim=-1)
    return tokens + torch.cat([emb_t, emb_h, emb_w], dim=-1)
```

簡略化された加算形式。**実 RoPE はペアチャンネルを周波数で回転**、位置情報は同じ。

## Divided Attention ブロック

```python
class DividedAttentionBlock(nn.Module):
    def __init__(self, dim=64, heads=2):
        super().__init__()
        self.time_attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.space_attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.ln1 = nn.LayerNorm(dim)
        self.ln2 = nn.LayerNorm(dim)
        self.ln3 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, 4*dim), nn.GELU(), nn.Linear(4*dim, dim))

    def forward(self, x, grid):
        T, H, W = grid
        n, seq, d = x.shape
        # 時間 attention：同 (h, w)、t 軸方向
        xt = x.view(n, T, H*W, d).permute(0, 2, 1, 3).reshape(n*H*W, T, d)
        a, _ = self.time_attn(self.ln1(xt), self.ln1(xt), self.ln1(xt), need_weights=False)
        xt = (xt + a).reshape(n, H*W, T, d).permute(0, 2, 1, 3).reshape(n, seq, d)
        # 空間 attention：同 t、(h, w) 軸方向
        xs = xt.view(n, T, H*W, d).reshape(n*T, H*W, d)
        a, _ = self.space_attn(self.ln2(xs), self.ln2(xs), self.ln2(xs), need_weights=False)
        xs = (xs + a).reshape(n, T, H*W, d).reshape(n, seq, d)
        xs = xs + self.mlp(self.ln3(xs))
        return xs
```

**時間 attention** が各空間位置内で時間軸を attend、**空間 attention** が各フレーム内で空間を attend。**$O(T^2 + (HW)^2)$ の 2 演算で $O((THW)^2)$ を回避**——TimeSformer と全現代動画 DiT のコア。

## Tiny 動画 DiT を構成

```python
class TinyVideoDiT(nn.Module):
    def __init__(self, in_channels=4, dim=64, depth=2, heads=2):
        super().__init__()
        self.patch = VideoPatch3D(in_channels=in_channels, dim=dim,
                                   patch_t=2, patch_h=2, patch_w=2)
        self.blocks = nn.ModuleList([DividedAttentionBlock(dim, heads) for _ in range(depth)])
        self.out = nn.Linear(dim, in_channels * 2 * 2 * 2)

    def forward(self, x):
        tokens, grid = self.patch(x)
        for blk in self.blocks: tokens = blk(tokens, grid)
        return self.out(tokens), grid

# 形状確認
vid = torch.randn(1, 4, 8, 16, 16)
model = TinyVideoDiT()
out, grid = model(vid)
print(f"入力:    {tuple(vid.shape)}")                                    # (1, 4, 8, 16, 16)
print(f"グリッド: {grid}")                                                # (4, 8, 8)
print(f"出力:    {tuple(out.shape)}")                                    # (1, 256, 32)
```

**動作する動画生成器ではない**、各部品が正しく形状を維持する**構造デモ**。

---

# Use It — 2026 年の本番アクセス

| モデル | 提供元 | 経路 |
|---|---|---|
| **Sora 2 API** | OpenAI | text-to-video + 同期音声、プレミアム |
| **Runway Gen-5 / GWM-1** | Runway | image-to-video、インタラクティブ世界 |
| **Wan-Video 2.1 / HunyuanVideo** | コミュニティ | オープンソース自前ホスト |
| **Cosmos / Cosmos-Drive** | NVIDIA | 運転シミュレーション、オープン重み |
| **Genie 3** | DeepMind | 研究プレビュー、アクセス申請 |

## インタラクティブ世界モデルデモ構築

1. Wan-Video から始める（品質）
2. インタラクティブ性のため**潜在行動アダプタ**を上に層

## 自動運転シミュレーション

**Cosmos-Drive** が 2026 年のオープンリファレンス。

## ロボティクス（実運用）

```
1. 言語ゴール → VLM (Qwen3-VL) → 高レベル計画
2. 計画 → 潜在行動動画モデル → 想像ロールアウト
3. ロールアウト → 逆動力学モデル → 低レベル行動
4. 実行行動 → 観測 → ステップ 1 に戻る
```

---

# AIとのつながり

| 概念 | どこで使われるか |
|---|---|
| 動画 DiT | Sora・Genie・Cosmos——全現代動画生成 |
| Divided Attention | TimeSformer・ViViT・VideoMAE・全動画 Transformer |
| 潜在行動モデル | Genie 系、ゲーム AI、ロボティクスシミュレーション |
| FVD | 動画生成評価の標準 |
| 物体恒常性 | あらゆる動画モデルの暗黙的目標、ベンチマーク化されつつある |
| 逆動力学モデル | imitation learning・ロボティクス sim-to-real |
| Cosmos-Drive | 自動運転データ拡張、コーナーケース生成 |
| 世界モデル + RL | DreamerV3、サンプル効率的強化学習 |

---

# 演習

1. **(易)** 5 秒 360p 動画（patch-t=2, patch-h=8, patch-w=8）の**トークン数を計算**。このサイズでの attention のメモリを推論。
2. **(中)** 上の divided attention ブロックを **full joint attention** ブロックに置換、形状とパラメータ数を測定。実動画モデルで divided が必要な理由を説明。
3. **(難)** **最小潜在行動動画モデル**を構築：(frame_t, action_t, frame_{t+1}) トリプル（任意の単純 2D ゲーム）のデータセットで、行動埋め込みで条件付けた tiny 動画 DiT を訓練。**異なる行動が異なる次フレームを生成**することを示せ。

---

# 用語集

| 用語 | よく言われる説明 | 本当の意味 |
|---|---|---|
| 世界モデル | 「学習済みシミュレータ」 | 状態と行動から将来観測を予測するモデル |
| 動画 DiT | 「時空 Transformer」 | 3D パッチ化と divided attention を持つ拡散 Transformer |
| 潜在行動 | 「推論済み制御」 | フレームペアから推論された離散/連続行動潜在、次フレーム生成の条件付けに使用 |
| Divided Attention | 「時間 → 空間」 | ブロックあたり 2 attention（時間軸・空間軸）、$O(N^2)$ を管理可能に |
| 物体恒常性 | 「物が現実に留まる」 | 動画モデルが学ぶべきシーン性質、食べ物・ガラス器具で典型的失敗 |
| FVD | 「Fréchet Video Distance」 | FID の動画版、主要視覚品質メトリック |
| 逆動力学モデル | 「観測 → 行動」 | (状態, 次状態) → それらを繋ぐ行動、ロボティクスループを閉じる |
| Cosmos-Drive | 「NVIDIA 運転シム」 | RL と評価用オープン重み自動運転世界モデル |

---

# さらに学ぶ

- [Sora 技術レポート（OpenAI）](https://openai.com/index/video-generation-models-as-world-simulators/)
- Bruce et al. (2024): [Genie: Generative Interactive Environments](https://arxiv.org/abs/2402.15391) — 潜在行動世界モデル
- Bertasius et al. (2021): [TimeSformer](https://arxiv.org/abs/2102.05095) — divided attention
- Hafner et al. (2023): [DreamerV3](https://arxiv.org/abs/2301.04104) — RL 用世界モデル
- [Cosmos-Drive-Dreams (NVIDIA, 2025)](https://research.nvidia.com/labs/toronto-ai/cosmos-drive-dreams/) — 運転世界モデル
- [Top 10 Video Generation Models 2026 (DataCamp)](https://www.datacamp.com/blog/top-video-generation-models)
- [From Video Generation to World Model サーベイ](https://github.com/ziqihuangg/Awesome-From-Video-Generation-to-World-Model/)
