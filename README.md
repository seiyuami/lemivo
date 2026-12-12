# Lemivo

（開発コードネーム：バーチャルボイス・アドバンス／VVA）

VOICEVOX 互換サブセットの HTTP API で、ONNX 形式の読み上げモデル（カセット）を鳴らす自作エンジンです。
本体には音声モデルを含みません。モデルは利用者が各自で用意し、フォルダに入れて差し替えます。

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

## 仕様と出自

- モデル形式の仕様は `spec/SPEC.md`
- 本パッケージのコードが自作であることの記録は `docs/PROVENANCE.md`
- 依存ライブラリとライセンスは `docs/DEPENDENCIES.md`
- 喋りの速度と抑揚の調整方法は `docs/SETTINGS.md`
- ファイルの完全性は `MANIFEST.sha256` で検証できます（`sha256sum -c MANIFEST.sha256`）
