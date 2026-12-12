"""SBV2 方式モデルの推論パイプライン（自前再実装）。

goldcitybase2 のような Style-Bert-VITS2 (JP-Extra) 系 ONNX 資産を、
VVA エンジンから鳴らすための受け口。構成:

  テキスト -> 正規化 -> g2p (phones/tones/word2ph)   [frontend_sbv2]
           -> 文字トークナイザで BERT 入力 ID 化       [frontend_sbv2]
           -> base BERT (int8 ONNX) で隠れ状態を取得
           -> word2ph を blank 挿入分に拡張して音素長へ展開
           -> 生成部 ONNX (x_tst/tones/language/bert/style_vec/...)

入出力の契約は実資産 (bert_base_int8.onnx / goldcitybase2.onnx) の
入出力仕様と、参照データ (phasec_refs5.npz) との照合で確認したもの。
参照コードの文章は複製していない。

音素 ID 表はモデルの語彙データ（相互運用のための事実データ）であり、
PAD "_" + 全言語音素のソート済み和集合 + 句読点/SP/UNK で決まる。
日本語トーンのオフセットは 6、言語 ID は JP=1。
"""
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort

from .frontend_sbv2 import (
    CharTokenizer,
    g2p,
    normalize_text,
    text_to_sep_kata,
)

# ---------------------------------------------------------------- 音素表
# モデル語彙の構成データ。ID はこの並びで固定される。

_PUNCTUATIONS = ["!", "?", "…", ",", ".", "'", "-"]
_ZH = [
    "E", "En", "a", "ai", "an", "ang", "ao", "b", "c", "ch", "d", "e",
    "ei", "en", "eng", "er", "f", "g", "h", "i", "i0", "ia", "ian",
    "iang", "iao", "ie", "in", "ing", "iong", "ir", "iu", "j", "k",
    "l", "m", "n", "o", "ong", "ou", "p", "q", "r", "s", "sh", "t",
    "u", "ua", "uai", "uan", "uang", "ui", "un", "uo", "v", "van",
    "ve", "vn", "w", "x", "y", "z", "zh", "AA", "EE", "OO",
]
_JP = [
    "N", "a", "a:", "b", "by", "ch", "d", "dy", "e", "e:", "f", "g",
    "gy", "h", "hy", "i", "i:", "j", "k", "ky", "m", "my", "n", "ny",
    "o", "o:", "p", "py", "q", "r", "ry", "s", "sh", "t", "ts", "ty",
    "u", "u:", "w", "y", "z", "zy",
]
_EN = [
    "aa", "ae", "ah", "ao", "aw", "ay", "b", "ch", "d", "dh", "eh",
    "er", "ey", "f", "g", "hh", "ih", "iy", "jh", "k", "l", "m", "n",
    "ng", "ow", "oy", "p", "r", "s", "sh", "t", "th", "uh", "uw",
    "V", "w", "y", "z", "zh",
]

SYMBOLS = ["_"] + sorted(set(_ZH + _JP + _EN)) + _PUNCTUATIONS + ["SP", "UNK"]
SYMBOL_ID = {s: i for i, s in enumerate(SYMBOLS)}

JP_TONE_OFFSET = 6   # 言語別トーン ID の開始位置（ZH の 6 トーンの後）
JP_LANGUAGE_ID = 1   # ZH=0, JP=1, EN=2


def expand_with_blank(phones, tones):
    """音素列に blank ("_") を挿入した生成部入力列を作る。

    各音素の前に "_" を置き、末尾にも "_" を1つ付ける。
    トーンは blank が 0、実音素は日本語オフセットを加えた値。
    言語 ID は blank が 0、実音素は JP=1。
    """
    ex_phones, ex_tones, ex_lang = [], [], []
    for phone, tone in zip(phones, tones):
        ex_phones += ["_", phone]
        ex_tones += [0, tone + JP_TONE_OFFSET]
        ex_lang += [0, JP_LANGUAGE_ID]
    ex_phones.append("_")
    ex_tones.append(0)
    ex_lang.append(0)
    return ex_phones, ex_tones, ex_lang


def expand_word2ph(word2ph):
    """BERT 特徴展開用の word2ph を blank 挿入分に拡張する。"""
    expanded = [n * 2 for n in word2ph]
    expanded[0] += 1
    return expanded


# ---------------------------------------------------------------- ユーザー辞書

class UserDict:
    """表記 -> 読み（カタカナ）のユーザー辞書。

    方式: 「読みが変わる場合のみ上書き」。
    辞書の読みが、エンジン既定の読み（pyopenjtalk の単体読み）と
    すでに同じ表記については本文を置き換えない（BERT 入力の文字が
    無駄に変わり、トークン列がずれるのを避けるため）。
    既定の読みと異なる場合にだけ、本文中の表記を読み（カタカナ）で置換する。
    """

    def __init__(self, entries: dict):
        self.entries = dict(entries)

    @classmethod
    def load(cls, path: Path):
        if not path.exists():
            return cls({})
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls(data)

    def _default_yomi(self, surface: str) -> str:
        _, sep_kata = text_to_sep_kata(normalize_text(surface))
        return "".join(sep_kata)

    def apply(self, text: str) -> str:
        result = text
        for surface, yomi in self.entries.items():
            if surface not in result:
                continue
            if self._default_yomi(surface) == yomi:
                continue  # 読みが変わらないので上書きしない
            result = result.replace(surface, yomi)
        return result


# ---------------------------------------------------------------- 本体

class Sbv2Model:
    """SBV2 資産一式（BERT ONNX + 生成部 ONNX + スタイルベクトル）。"""

    def __init__(self, model_dir: Path):
        manifest = json.loads((model_dir / "sbv2.json").read_text(encoding="utf-8"))
        self.display_name = manifest.get("display_name", model_dir.name)
        self.credit = manifest.get("credit", "")
        self.sample_rate = int(manifest.get("sample_rate", "44100"))
        self.style_names = manifest.get("styles", ["ノーマル"])
        self.sdp_ratio = float(manifest.get("sdp_ratio", 0.2))
        self.default_speed = float(manifest.get("default_speed", 1.0))

        providers = ["CPUExecutionProvider"]
        self.bert_session = ort.InferenceSession(
            str(model_dir / manifest.get("bert_file", "bert.onnx")),
            providers=providers,
        )
        self.gen_session = ort.InferenceSession(
            str(model_dir / manifest.get("generator_file", "generator.onnx")),
            providers=providers,
        )
        self.generator_path = model_dir / manifest.get(
            "generator_file", "generator.onnx")
        self._seed_sessions = None
        self.style_vectors = np.load(
            model_dir / manifest.get("style_file", "style_vectors.npy")
        ).astype(np.float32)
        self.tokenizer = CharTokenizer(model_dir / manifest.get("vocab_file", "vocab.txt"))
        self.user_dict = UserDict.load(model_dir / "user_dict.json")

    # ------------------------------------------------------------ 前処理

    def encode_text(self, text: str):
        """テキスト -> 生成部入力 (phone_ids, tones, langs, bert_feat)。

        BERT 入力は単語分割した表記列をつないだ文字列を使う
        （参照データの input_ids と一致することを照合済み）。
        """
        text = self.user_dict.apply(text)
        norm = normalize_text(text)
        phones, tones, word2ph = g2p(norm, self.tokenizer)
        sep_text, _ = text_to_sep_kata(norm)
        input_ids = self.tokenizer.encode("".join(sep_text))
        attention = [1] * len(input_ids)
        hidden = self.bert_session.run(
            ["feat"],
            {
                "input_ids": np.array([input_ids], dtype=np.int64),
                "attention_mask": np.array([attention], dtype=np.int64),
            },
        )[0][0]  # [seq, 768]
        feat = np.repeat(hidden, expand_word2ph(word2ph), axis=0).T  # [768, phones]
        ex_phones, ex_tones, ex_lang = expand_with_blank(phones, tones)
        assert feat.shape[1] == len(ex_phones), (feat.shape, len(ex_phones))
        phone_ids = [SYMBOL_ID[p] for p in ex_phones]
        return phone_ids, ex_tones, ex_lang, feat.astype(np.float32)

    # ------------------------------------------------------------ 合成

    def synthesize(self, text: str, speaker: int = 0,
                   speed: float = 1.0, volume: float = 1.0,
                   sdp_ratio: float = None,
                   seed: int = None) -> np.ndarray:
        phone_ids, tones, langs, feat = self.encode_text(text)
        style = self.style_vectors[speaker] if self.style_vectors.ndim == 2 \
            else self.style_vectors
        feed = {
            "x_tst": np.array([phone_ids], dtype=np.int64),
            "x_tst_lengths": np.array([len(phone_ids)], dtype=np.int64),
            "sid": np.array([speaker], dtype=np.int64),
            "tones": np.array([tones], dtype=np.int64),
            "language": np.array([langs], dtype=np.int64),
            "bert": feat[None],
            "style_vec": np.array(style, dtype=np.float32).reshape(1, -1),
            "length_scale": np.array(1.0 / (speed * self.default_speed),
                                     dtype=np.float32),
            "sdp_ratio": np.array(
                self.sdp_ratio if sdp_ratio is None else sdp_ratio,
                dtype=np.float32),
            "noise_scale": np.array(0.667, dtype=np.float32),
            "noise_scale_w": np.array(0.8, dtype=np.float32),
        }
        if seed is None:
            audio = self.gen_session.run(["output"], feed)[0].reshape(-1)
        else:
            audio = self._run_seeded(feed, len(phone_ids), int(seed))
        return np.clip(audio * volume, -1.0, 1.0).astype(np.float32)

    # -------------------------------------------------- シード固定合成
    # 生成部 ONNX の乱数はグラフ内部の RandomNormalLike 2ノード
    # （SDP 用と主ノイズ用）で、外部からシードを渡す入口がない。
    # そこで両ノードを外部入力に置き換えたグラフを自前で組み、
    # ノイズを numpy 側でシードから生成して流し込む。
    # 主ノイズの形状は SDP の出力（＝発話長）に依存するため、
    # A（SDP のみ置換し主ノイズの参照テンソルも出力する）で形状を
    # 取得し、B（両方置換）で本合成を行う二段実行にする。

    def _build_seed_sessions(self):
        import onnx

        model = onnx.load(str(self.generator_path))
        random_nodes = [n for n in model.graph.node
                        if n.op_type == "RandomNormalLike"]
        sdp_nodes = [n for n in random_nodes if "sdp" in n.name.lower()]
        main_nodes = [n for n in random_nodes if n not in sdp_nodes]
        if len(sdp_nodes) != 1 or len(main_nodes) != 1:
            raise RuntimeError(
                "シード固定に未対応の生成部です"
                f"（RandomNormalLike: SDP {len(sdp_nodes)} 件 /"
                f" 主 {len(main_nodes)} 件）")
        sdp_out = sdp_nodes[0].output[0]
        main_out = main_nodes[0].output[0]
        main_like = main_nodes[0].input[0]

        def build(replace_main: bool):
            m = onnx.load(str(self.generator_path))
            g = m.graph

            def add_noise_input(name: str):
                inp = onnx.ValueInfoProto()
                inp.name = name
                inp.type.tensor_type.elem_type = onnx.TensorProto.FLOAT
                for _ in range(3):
                    inp.type.tensor_type.shape.dim.add()
                g.input.append(inp)

            add_noise_input("ext_noise_sdp")
            if replace_main:
                add_noise_input("ext_noise_main")
            nodes = []
            for n in g.node:
                if n.op_type == "RandomNormalLike" and n.output[0] == sdp_out:
                    idn = onnx.NodeProto()
                    idn.op_type = "Identity"
                    idn.name = "/ExtNoiseSdp"
                    idn.input.append("ext_noise_sdp")
                    idn.output.append(sdp_out)
                    nodes.append(idn)
                elif (replace_main and n.op_type == "RandomNormalLike"
                        and n.output[0] == main_out):
                    idn = onnx.NodeProto()
                    idn.op_type = "Identity"
                    idn.name = "/ExtNoiseMain"
                    idn.input.append("ext_noise_main")
                    idn.output.append(main_out)
                    nodes.append(idn)
                else:
                    nodes.append(n)
            del g.node[:]
            g.node.extend(nodes)
            if not replace_main:
                extra = onnx.ValueInfoProto()
                extra.name = main_like
                g.output.append(extra)
            return ort.InferenceSession(
                m.SerializeToString(), providers=["CPUExecutionProvider"])

        session_a = build(replace_main=False)
        session_b = build(replace_main=True)
        self._seed_sessions = (session_a, session_b, main_like)

    def _run_seeded(self, feed: dict, n_phones: int, seed: int) -> np.ndarray:
        if self._seed_sessions is None:
            self._build_seed_sessions()
        session_a, session_b, main_like = self._seed_sessions
        rng = np.random.default_rng(seed)
        sdp_noise = rng.standard_normal((1, 2, n_phones)).astype(np.float32)
        feed_a = dict(feed)
        feed_a["ext_noise_sdp"] = sdp_noise
        _, like = session_a.run(["output", main_like], feed_a)
        main_noise = rng.standard_normal(like.shape).astype(np.float32)
        feed_b = dict(feed)
        feed_b["ext_noise_sdp"] = sdp_noise
        feed_b["ext_noise_main"] = main_noise
        return session_b.run(["output"], feed_b)[0].reshape(-1)
