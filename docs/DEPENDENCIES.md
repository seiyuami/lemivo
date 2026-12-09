# 依存ライブラリとライセンス — バーチャルボイス・アドバンス（VVA）

エンジン本体が利用する第三者ライブラリの一覧です。いずれも許容的（permissive）ライセンスで、
通常のライブラリ利用（リンク／import）の範囲で使用しています。本体にコードは複製していません。

| ライブラリ | バージョン | ライセンス | 用途 |
|---|---|---|---|
| FastAPI | 0.165.2 | MIT | HTTP API |
| Uvicorn | 0.55.0 | BSD-3-Clause | ASGI サーバー |
| Starlette | 1.10.0 | BSD-3-Clause | FastAPI の基盤 |
| Pydantic | 2.14.4 | MIT | データ検証 |
| NumPy | 2.5.5 | BSD-3-Clause ほか | 数値計算 |
| ONNX Runtime | 1.32.0 | MIT | ONNX 推論 |
| SoundFile | 0.14.0 | BSD-3-Clause | WAV 書き出し（同梱 libsndfile は LGPL） |
| pyopenjtalk | 0.4.1 | MIT（パッケージ表示） | 日本語テキスト解析 |

注記：

- pyopenjtalk が内包する辞書データ等の条件は、配布形態を確定する段階で再確認すること（2026-12-09 時点で未確認）
- バージョンは開発環境（2026-12-09）での実測値です
