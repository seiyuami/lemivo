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
| ONNX | 1.23.2 | Apache-2.0 | シード固定時のグラフ書き換え（遅延 import。通常合成では未使用） |
| SoundFile | 0.14.0 | BSD-3-Clause | WAV 書き出し（同梱 libsndfile は LGPL） |
| pyopenjtalk | 0.4.1 | MIT（パッケージ表示） | 日本語テキスト解析 |

注記：

- pyopenjtalk が内包する辞書データ等の条件は 2026-12-12 に実物で確認済み：パッケージ本体は MIT、内包辞書（open_jtalk_dic_utf_8-1.11）の COPYING は NAIST（Copyright (c) 2009, Nara Institute of Science and Technology）と UniDic コンソーシアム（Copyright (c) 2011-2017）のいずれも BSD 型（著作権表示の保持が条件）。内包 htsvoice「Mei」は CC BY 3.0（MMDAgent Project Team）だが、当エンジンは音声合成に htsvoice を使用しない。本パッケージは pyopenjtalk を同梱せず requirements 経由で利用者が導入するため、辞書の再配布には当たらない。将来 exe 等で Python 環境ごと同梱する場合は、NAIST／UniDic の著作権表示の同梱が必要になる
- バージョンは開発環境（2026-12-09）での実測値です
