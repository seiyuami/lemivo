"""Koenoha型 Linux エンジン（仕様 v0.1）。

VOICEVOX 互換サブセットの HTTP API で、ONNX の自作モデルを鳴らす。
GUI 不要・ヘッドレス前提。起動: python -m engine.main --port 50021 --model-dir models/dummy
"""
import argparse
import io
import uuid
from pathlib import Path

import numpy as np
import onnxruntime as ort
import soundfile as sf
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response

from .frontend import build_query, query_to_tokens

ENGINE_VERSION = "0.1.0"


class Engine:
    def __init__(self, model_dir: Path):
        self.speaker_uuid = str(uuid.uuid5(uuid.NAMESPACE_URL, f"koenoha-server/{model_dir.name}"))
        # モデル型判別: sbv2.json があれば SBV2 方式、無ければ自作 VITS (仕様 v0.1)
        if (model_dir / "sbv2.json").exists():
            from .sbv2 import Sbv2Model
            self.kind = "sbv2"
            self.sbv2 = Sbv2Model(model_dir)
            self.session = None
            self.display_name = self.sbv2.display_name
            self.credit = self.sbv2.credit
            self.sample_rate = self.sbv2.sample_rate
            return
        self.kind = "vits"
        self.sbv2 = None
        model_path = model_dir / "model.onnx"
        self.session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        meta = self.session.get_modelmeta().custom_metadata_map
        self.display_name = meta.get("display_name", model_dir.name)
        self.credit = meta.get("credit", "")
        self.sample_rate = int(meta.get("sample_rate", "22050"))

    def speakers(self):
        if self.kind == "sbv2":
            styles = [
                {"name": name, "id": i, "type": "talk"}
                for i, name in enumerate(self.sbv2.style_names)
            ]
        else:
            styles = [{"name": "ノーマル", "id": 0, "type": "talk"}]
        return [{
            "name": self.display_name,
            "speaker_uuid": self.speaker_uuid,
            "styles": styles,
            "version": ENGINE_VERSION,
        }]

    def audio_query(self, text: str) -> dict:
        query = build_query(text, sample_rate=self.sample_rate)
        if self.kind == "sbv2":
            # SBV2 の合成はモーラ列ではなく原文テキストを入力とするため、
            # 拡張フィールドに原文を保持する（VOICEVOX 本来の項目はそのまま）
            query["_text"] = text
        return query

    def synthesize(self, query: dict, speaker: int = 0) -> bytes:
        if self.kind == "sbv2":
            text = query.get("_text") or query.get("kana", "")
            speed = float(query.get("speedScale", 1.0)) or 1.0
            volume = float(query.get("volumeScale", 1.0))
            sdp = query.get("_sdp_ratio")
            seed = query.get("_seed")
            audio = self.sbv2.synthesize(
                text, speaker=speaker, speed=speed, volume=volume,
                sdp_ratio=None if sdp is None else float(sdp),
                seed=None if seed is None else int(seed))
            buf = io.BytesIO()
            sf.write(buf, audio, self.sample_rate, subtype="PCM_16", format="WAV")
            return buf.getvalue()
        tokens, durs = query_to_tokens(query)
        feed = {
            "tokens": np.array([tokens], dtype=np.int64),
            "token_lengths": np.array([len(tokens)], dtype=np.int64),
            "scales": np.array([0.667, 0.8], dtype=np.float32),
            "duration_scale": np.array([durs], dtype=np.float32),
        }
        audio = self.session.run(["audio"], feed)[0][0]
        volume = float(query.get("volumeScale", 1.0))
        audio = np.clip(audio * volume, -1.0, 1.0).astype(np.float32)
        buf = io.BytesIO()
        sf.write(buf, audio, self.sample_rate, subtype="PCM_16", format="WAV")
        return buf.getvalue()


def create_app(engine: Engine) -> FastAPI:
    app = FastAPI(title="koenoha-server", version=ENGINE_VERSION)

    @app.get("/version")
    def version():
        return JSONResponse(ENGINE_VERSION)

    @app.get("/speakers")
    def speakers():
        return engine.speakers()

    @app.post("/audio_query")
    def audio_query(text: str, speaker: int = 0):
        return engine.audio_query(text)

    @app.post("/synthesis")
    async def synthesis(request: Request, speaker: int = 0):
        query = await request.json()
        wav = engine.synthesize(query, speaker=speaker)
        return Response(content=wav, media_type="audio/wav")

    return app


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=50021)
    parser.add_argument("--model-dir", default="models/dummy")
    args = parser.parse_args()

    engine = Engine(Path(args.model_dir))
    app = create_app(engine)
    import uvicorn
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
