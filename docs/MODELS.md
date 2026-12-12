# モデルの用意（SBV2 形式）

Lemivo 本体には音声モデルが含まれていません。この文書では、SBV2（Style-Bert-VITS2）形式の学習済みモデルを、Lemivo で使える形に揃える手順を説明します。

## 前提

- 使うモデルの権利とライセンスは、利用者自身が確認してください（README の「重要事項」を参照）。
- 変換には SBV2 公式リポジトリのツールを使います。本リポジトリにはそのツールを同梱していません。ツールの入手と使い方は、SBV2 公式リポジトリの案内に従ってください。
- モデルの学習方法は本書の対象外です。学習については SBV2 公式リポジトリ（https://github.com/litagin02/Style-Bert-VITS2）の案内を参照してください。本書は、学習済みモデルを Lemivo で使う形に揃える手順です。

## 必要なファイル（5点）

モデルフォルダ（`models/<モデル名>/`）には、次の5ファイルを揃えます。

| ファイル | 役割 | 用意のしかた |
|---|---|---|
| `generator.onnx` | 生成モデル | 学習済みモデル（.safetensors）を公式の変換ツールで ONNX 化したもの |
| `bert.onnx` | BERT モデル | そのモデルが学習に使った BERT を ONNX 化し、int8 量子化したもの |
| `style_vectors.npy` | スタイルベクトル | 学習済みモデルに付属するものをそのまま置く |
| `vocab.txt` | BERT の語彙 | その BERT に付属する語彙ファイル |
| `sbv2.json` | 設定 | ひな形は `docs/SETTINGS.md` の設定例を参照 |

## 手順

### 1. 学習済みモデルを用意する

SBV2 で学習したモデル（.safetensors、config.json、style_vectors.npy が揃っているもの）を用意します。なお、config.json は変換のときに参照するもので、Lemivo のモデルフォルダに置く5ファイルには含まれません。

### 2. 生成部を ONNX 化する

SBV2 公式リポジトリの `convert_onnx.py` を使います。

```bash
python convert_onnx.py --model <学習済みモデル.safetensors のパス>
```

モデルの隣に `.onnx` ファイルが生成されます。これを `generator.onnx` としてモデルフォルダへ置きます。

### 3. BERT を用意する

そのモデルが学習に使った BERT（JP-Extra 系のモデルであれば、SBV2 に付属する日本語 BERT）を ONNX 形式にし、int8 量子化したものを `bert.onnx` として置きます。`vocab.txt` は、同じ BERT に付属する語彙ファイルです。

量子化しない形（fp32）でも動作はしますが、ファイルサイズと使用メモリが大きくなります。Lemivo の軽さを活かすには int8 量子化版を推奨します。

int8 量子化は、ONNX Runtime の量子化機能で動的量子化するのが一例です。

```python
from onnxruntime.quantization import quantize_dynamic, QuantType

quantize_dynamic(
    model_input="bert_fp32.onnx",   # ONNX 化した BERT
    model_output="bert.onnx",       # 量子化後の出力
    weight_type=QuantType.QInt8,
)
```

### 4. スタイルベクトルと設定を置く

- `style_vectors.npy` は、学習済みモデルに付属するものをそのまま置きます
- `sbv2.json` は `docs/SETTINGS.md` の設定例をひな形に書き、`display_name` と `sample_rate` を自分のモデルに合わせます

### 5. 起動して確認する

```bash
./start.sh models/<モデル名>
```

起動したら、README の「構築例」にある curl の手順で、`/audio_query` と `/synthesis` が通り、音声が返ることを確認してください。

## うまくいかないとき

- サーバーが起動に失敗する場合は、`sbv2.json` の文法エラーと、ファイル名の不一致をまず疑ってください
- 起動はするが音が出ない・エラーになる場合は、README の「サポートについて」にある「エンジン起因」と「モデル起因」の切り分けを参照してください
