# SBV2 形式の契約（モデルフォルダの仕様）

Lemivo が SBV2 形式のモデルを読み込むときの約束事（契約）をまとめた文書です。
モデルの用意の手順は `docs/MODELS.md`、喋りの調整は `docs/SETTINGS.md` を参照してください。
単一ONNX形式の仕様は `spec/SPEC.md` が正本です。

## 形式の判定

モデルフォルダに `sbv2.json` があれば SBV2 形式として読み込みます。
無ければ単一ONNX形式（`model.onnx`）として読み込みます。

## ファイル構成

配置は `models/<モデル名>/` です。

| ファイル | 必須 | 役割 |
|---|---|---|
| `sbv2.json` | 必須 | 設定ファイル（下記） |
| `generator.onnx` | 必須 | 生成モデル |
| `bert.onnx` | 必須 | BERT モデル |
| `style_vectors.npy` | 必須 | スタイルベクトル |
| `vocab.txt` | 必須 | BERT の語彙ファイル（1行に1トークン） |
| `user_dict.json` | 任意 | 読み替え辞書（表記→読みの対応表。無い場合は辞書なしとして動作） |

ファイル名は既定の名前と異なる場合、`sbv2.json` の各項目で指定できます。

## sbv2.json の項目

すべての項目は任意で、省略した場合は既定値を使います。

| 項目 | 既定値 | 意味 |
|---|---|---|
| `display_name` | フォルダ名 | `/speakers` で返す表示名 |
| `credit` | 空 | クレジット表記 |
| `sample_rate` | 44100 | 出力 WAV のサンプリングレート（Hz）。モデルの学習時の値に合わせる |
| `styles` | `["ノーマル"]` | スタイル名の配列。API の話者ID（speaker）はこの並び順（0始まり）に対応する |
| `bert_file` | `bert.onnx` | BERT モデルのファイル名 |
| `generator_file` | `generator.onnx` | 生成モデルのファイル名 |
| `style_file` | `style_vectors.npy` | スタイルベクトルのファイル名 |
| `vocab_file` | `vocab.txt` | 語彙ファイルの名前 |
| `default_speed` | 1.0 | 喋る速度の既定値 |
| `sdp_ratio` | 0.2 | 抑揚の振れ幅の既定値 |

調整の目安は `docs/SETTINGS.md` を参照してください。

## 生成モデル（generator.onnx）の入出力

入力テンソル（名前と内容が契約です）：

| 名前 | 型 | 内容 |
|---|---|---|
| `x_tst` | int64 | 音素ID列 |
| `x_tst_lengths` | int64 | 音素列の長さ |
| `sid` | int64 | スタイルの番号（`styles` の並び順） |
| `tones` | int64 | アクセント（トーン）列 |
| `language` | int64 | 言語ID列 |
| `bert` | float32 | BERT の特徴量（後述） |
| `style_vec` | float32 | スタイルベクトル（1行分） |
| `length_scale` | float32 | 長さの倍率（速度の逆数） |
| `sdp_ratio` | float32 | 抑揚の振れ幅 |
| `noise_scale` | float32 | ノイズ量（エンジン側で 0.667 固定） |
| `noise_scale_w` | float32 | ノイズ量その2（エンジン側で 0.8 固定） |

出力は `output` という名前の音声波形（float32）です。

SBV2 公式の変換ツール（convert_onnx.py）で変換した生成モデルは、この入出力を満たします。

## BERT モデル（bert.onnx）の入出力

- 入力：`input_ids` と `attention_mask`（ともに int64）
- 出力：`feat` という名前の特徴量列

BERT の出力次元と、生成モデルの `bert` 入力の次元が一致している必要があります。
検証済みの構成は、出力次元 768 の BERT（base 系）です。

## スタイルベクトル（style_vectors.npy）

- float32 の配列で、形は「スタイル数 × 次元数」
- 行の並びは `sbv2.json` の `styles` の並びと対応します
- 次元数は生成モデルが期待する値に合わせます

## サンプリングレートの決まり方

出力 WAV のサンプリングレートは、`sbv2.json` の `sample_rate` の値そのものです。
エンジン側でのリサンプリングは行いません。

## シード固定の前提

シード固定（AudioQuery の拡張フィールド `_seed`）が使えるのは、生成モデルの
グラフ内に乱数生成ノード（RandomNormalLike）が「SDP 用に1件」「主ノイズ用に1件」
ある場合だけです。構成が異なる生成モデルでは、シード指定時にエラーになります
（シード未指定の通常合成は影響を受けません）。
