# Koenoha型サーバー インターフェース仕様 v0.1（2026-12-07 固定）

自作エンジン（Linux）と自作モデル（学習側）の間の契約。正本はこのファイル。
設計の手本は Koenoha v1.0.0 の配布物の実測（2026-12-07、Muse 調査）。
付属モデル（つくよみちゃん）は規約により使わない。本仕様は自作モデル専用。

## 1. モデルファイル

- 配置: `models/<話者名>/model.onnx`（単一ファイル、外部データなし）
- 形式: ONNX、opset 17、PyTorch から書き出し
- メタデータ（metadata_props）に話者情報を埋め込む:
  - `display_name`: 表示名
  - `credit`: クレジット表記
  - `icon_png_base64` / `portrait_png_base64`: 任意
  - `sample_rate`: 出力サンプリングレート（数値文字列）※Koenoha には無いが自作仕様では必須とする
- 単一話者前提（話者ID入力なし）

## 2. 入出力

入力:
| 名前 | 型 | 形状 | 意味 |
|---|---|---|---|
| tokens | int64 | [batch, text] | 音素ID列（§3の表） |
| token_lengths | int64 | [batch] | 各列の有効長 |
| scales | float32 | [2] | [noise_scale, noise_scale_w]（既定 [0.667, 0.8]） |
| duration_scale | float32 | [batch, text] | トークンごとの長さ倍率（1.0=標準） |

出力:
| 名前 | 型 | 形状 | 意味 |
|---|---|---|---|
| audio | float32 | [batch, time] | 波形（-1.0〜1.0）、サンプリングレートはメタデータに従う |

## 3. 音素表（42種、ID固定）

フロントエンドは pyopenjtalk（OpenJTalk）の音素列を使う。実測（2026-12-07、
pyopenjtalk g2p の出力集合＋HTS音素インベントリ）に基づく。

- ID 0: `_`（パディング）
- ID 1〜41: `pau, cl, A, I, U, E, O, a, i, u, e, o, k, g, ky, gy, s, z, sh, j, t, d, ch, ts, n, ny, h, b, p, hy, by, py, f, m, my, y, r, ry, w, v, N`
  （大文字 A I U E O は無声化母音）
- 文の前後は `pau` で挟む（フロントエンド側の責務）

参考: Koenoha の語彙は45種。差分は相手側の内部特殊トークンと推定されるが、
自作側の契約としては本表で完結する（一致させる必要はない）。

## 4. サンプリングレート

- 22050 Hz を標準とする（学習側もこれに合わせる）

## 5. エンジン API（VOICEVOX互換サブセット）

- `GET /version` → エンジン版数
- `GET /speakers` → 話者一覧（モデルのメタデータから生成）
- `POST /audio_query?text=...&speaker=0` → AudioQuery JSON
  （accent_phrases / speedScale / pitchScale / intonationScale / volumeScale /
   outputSamplingRate / kana を含む VOICEVOX 形式）
- `POST /synthesis?speaker=0`（body: AudioQuery）→ WAV (22050 Hz, 16bit)
  - speedScale は duration_scale 全体への逆数倍率として反映
  - モーラごとの長さ編集は duration_scale へ反映
  - pitchScale / intonationScale は v0.1 では未反映（モデル入力に無いため。
    AudioQuery 上の値保持のみ）

## 6. 運用形

- Linux 上で単体起動できること（GUI不要、ヘッドレス）
- systemd で常駐可能、ポートは起動引数で指定（既定 50021）
- メモリ使用量の目安: 1GB級サーバーで VOICEVOX と同居可能なこと（フェーズ4で実測）
