# Lemivo

VOICEVOX 互換サブセットの HTTP API で、ONNX 形式の読み上げモデル（カセット）を鳴らす自作エンジンです。
本体には音声モデルを含みません。モデルは利用者が各自で用意し、フォルダに入れて差し替えます。

**軽さが特長です**：常駐メモリは約0.6GB、合成時のピークでも約696MB です。メモリ 1GB のサーバーで本番稼働している実績があります。GPU は不要で、CPU のみで動作します。

## 重要事項

- 本プロジェクトは **VOICEVOX プロジェクトとは無関係な非公式の独立実装**です。互換性は API のサブセットのみを対象としています。
- 本リポジトリは**エンジンのみ**を公開しています。音声モデル（ONNX）と BERT モデルは一切同梱していません。
- 利用者は、**自ら権利を有する、または再配布・利用が明確に許可されたライセンスのモデル**を各自で用意してください。本リポジトリは特定のモデルを推奨・誘導するものではありません。
- Style-Bert-VITS2 系モデルを使用する場合は、**各モデル作者が定めるライセンスを厳守**してください。
- **モデルの改変を禁じるライセンスでは、シード固定機能（モデルの ONNX グラフを書き換える処理）を使用しないでください。**
- 本人の同意のない実在人物の声の再現、なりすまし、詐欺、誤情報の生成への利用を禁止します。
- 「Lemivo」は日本で商標出願中です（ライセンスは商標の使用を許諾するものではありません）。

## 動作環境

- Linux、Python 3.12
- GPU 不要（CPU のみで動作）
- 依存ライブラリは `requirements.txt` を参照（すべて MIT / BSD 系の許容的ライセンス）

## 使い方

```bash
pip install -r requirements.txt

# モデルの配置：フォルダに model.onnx を置く
#   models/<モデル名>/model.onnx

# 起動
./start.sh models/<モデル名>
# または
python -m engine.main --host 127.0.0.1 --port 50021 --model-dir models/<モデル名>
```

## 構築例（SBV2 形式のモデルを使う場合）

![導入の流れ](docs/images/setup_flow.svg)

モデルフォルダには、次の5ファイルを揃えます（揃え方の手順は `docs/MODELS.md` を参照）。

```
models/<モデル名>/
  generator.onnx      生成モデル
  bert.onnx           BERT モデル（int8 量子化版を想定）
  style_vectors.npy   スタイルベクトル
  vocab.txt           BERT の語彙
  sbv2.json           設定（書き方は docs/SETTINGS.md）
```

起動して、API を叩くところまでの例です。

```bash
pip install -r requirements.txt
./start.sh models/<モデル名>

# 別ターミナルで：読み上げ文から AudioQuery を作る
curl -G -X POST --data-urlencode "text=こんにちは、レミーボです。" \
  "http://127.0.0.1:50021/audio_query?speaker=0" -o query.json

# AudioQuery を送って音声（WAV）を得る
curl -X POST "http://127.0.0.1:50021/synthesis?speaker=0" \
  -H "Content-Type: application/json" -d @query.json -o out.wav
```

## API（VOICEVOX 互換サブセット）

- `POST /audio_query?text=<テキスト>&speaker=0` → AudioQuery JSON
- `POST /synthesis?speaker=0`（body に AudioQuery JSON）→ WAV（22050Hz）

speaker は現在 0 のみ対応です。

## シード固定（拡張フィールド `_seed`）

AudioQuery の JSON に `"_seed": 42` のような整数を加えると、その合成は
シード固定になります。同じテキスト・同じ設定・同じシードでは、バイト
単位で同じ音声が返ります。未指定の場合は毎回ランダムです（従来動作）。

**メモリの注意**：シード指定時は推論セッションを追加で構築するため、
ピークメモリが約2.2GB になります（通常時は約696MB）。**メモリ 1GB の
サーバーではシード指定を使わないでください。** 合成時間も約2倍に
なります。詳細は `docs/RUNTIME_REQUIREMENTS.md` の「シード固定の
メモリ注意」を参照してください。

## サポートについて

本プロジェクトは開発者1名による個人運営です。限られた時間で開発・保守を行っているため、**すべての Issue に返信できるわけではありません**。対応はベストエフォートで、返信期限はお約束しません。

### 対応の優先順位

1. エンジン本体の明らかなバグ（クラッシュ、音声がまったく生成できない等）
2. 再現手順が揃っていて、エンジン起因と判断できる不具合
3. 機能要望（対応できるかは未定です）

質問や使い方の相談は Issue ではなく Discussions へお願いします。

### 「エンジン起因」と「モデル起因」の切り分け

- **エンジン起因として扱うもの**：特定の API パラメータで常にクラッシュする、ONNX Runtime の実行エラーが出る、`/audio_query`（モデルを使わない解析処理）で不具合が出る
- **モデル起因として原則対応しないもの**：特定のモデルでのみ発生する破綻・異音・無音、モデルの変換設定に起因する問題、学習済みモデル自体の品質の問題

切り分けの起点として、まず `/audio_query` が正常に返るかを確認してください。ここが正常で `/synthesis` のみ異常な場合は、モデル側の問題である可能性が高いです。

### バグ報告に必要な情報

- 使用したモデルの種類（SBV2 系／自作 VITS 系など。モデル本体は送らないでください）
- 発生した現象と、エラーログの全文（コードブロックで）
- 再現手順（`/audio_query` と `/synthesis` へ送った内容）
- 実行環境（OS、メモリ容量、シード指定の有無。同時リクエスト数も分かれば）

## 仕様と出自

- モデル形式の仕様は `spec/SPEC.md`
- モデルの用意のしかたは `docs/MODELS.md`
- 本パッケージのコードが自作であることの記録は `docs/PROVENANCE.md`
- 依存ライブラリとライセンスは `docs/DEPENDENCIES.md`
- 喋りの速度と抑揚の調整方法は `docs/SETTINGS.md`
- ファイルの完全性は `MANIFEST.sha256` で検証できます（`sha256sum -c MANIFEST.sha256`）
