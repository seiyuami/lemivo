"""テキスト解析フロントエンド（pyopenjtalk のフルコンテキストラベル基準）。

仕様 v0.1（spec/SPEC.md）の音素表に沿って、テキストをモーラ列＋アクセント句に分解し、
VOICEVOX 形式の AudioQuery を組み立てる。音素列はラベルの現音素を正とし、
無声化母音（A I U E O）や cl / N もラベルのまま採用する。
文頭・文末の sil は pau として扱う（仕様 §3）。
"""
import re

import pyopenjtalk

# 仕様 v0.1 §3 の音素表（順序＝ID。学習側・書き出し側と一致させること）
SYMBOLS = [
    "_",
    "pau", "cl", "A", "I", "U", "E", "O",
    "a", "i", "u", "e", "o",
    "k", "g", "ky", "gy", "s", "z", "sh", "j",
    "t", "d", "ch", "ts", "n", "ny",
    "h", "b", "p", "hy", "by", "py",
    "f", "m", "my", "y", "r", "ry", "w", "v", "N",
]
SYMBOL_ID = {s: i for i, s in enumerate(SYMBOLS)}

VOWELS = {"a", "i", "u", "e", "o", "A", "I", "U", "E", "O"}

_PH_RE = re.compile(r"-(.+?)\+")
_F_RE = re.compile(r"/F:(\d+)_(\d+)")

# 表示用カナ（子音音素, 母音）→ カナ。拗音の i/e は近似表記。
_KANA_ROWS = {
    "":   {"a": "ア", "i": "イ", "u": "ウ", "e": "エ", "o": "オ"},
    "k":  {"a": "カ", "i": "キ", "u": "ク", "e": "ケ", "o": "コ"},
    "g":  {"a": "ガ", "i": "ギ", "u": "グ", "e": "ゲ", "o": "ゴ"},
    "s":  {"a": "サ", "i": "シ", "u": "ス", "e": "セ", "o": "ソ"},
    "z":  {"a": "ザ", "i": "ジ", "u": "ズ", "e": "ゼ", "o": "ゾ"},
    "t":  {"a": "タ", "i": "チ", "u": "ツ", "e": "テ", "o": "ト"},
    "d":  {"a": "ダ", "i": "ヂ", "u": "ヅ", "e": "デ", "o": "ド"},
    "n":  {"a": "ナ", "i": "ニ", "u": "ヌ", "e": "ネ", "o": "ノ"},
    "h":  {"a": "ハ", "i": "ヒ", "u": "フ", "e": "ヘ", "o": "ホ"},
    "b":  {"a": "バ", "i": "ビ", "u": "ブ", "e": "ベ", "o": "ボ"},
    "p":  {"a": "パ", "i": "ピ", "u": "プ", "e": "ペ", "o": "ポ"},
    "m":  {"a": "マ", "i": "ミ", "u": "ム", "e": "メ", "o": "モ"},
    "y":  {"a": "ヤ", "i": "イ", "u": "ユ", "e": "エ", "o": "ヨ"},
    "r":  {"a": "ラ", "i": "リ", "u": "ル", "e": "レ", "o": "ロ"},
    "w":  {"a": "ワ", "i": "ウィ", "u": "ウ", "e": "ウェ", "o": "ヲ"},
    "ky": {"a": "キャ", "i": "キィ", "u": "キュ", "e": "キェ", "o": "キョ"},
    "gy": {"a": "ギャ", "i": "ギィ", "u": "ギュ", "e": "ギェ", "o": "ギョ"},
    "sh": {"a": "シャ", "i": "シ", "u": "シュ", "e": "シェ", "o": "ショ"},
    "j":  {"a": "ジャ", "i": "ジ", "u": "ジュ", "e": "ジェ", "o": "ジョ"},
    "ch": {"a": "チャ", "i": "チ", "u": "チュ", "e": "チェ", "o": "チョ"},
    "ts": {"a": "ツァ", "i": "ツィ", "u": "ツ", "e": "ツェ", "o": "ツォ"},
    "ny": {"a": "ニャ", "i": "ニィ", "u": "ニュ", "e": "ニェ", "o": "ニョ"},
    "hy": {"a": "ヒャ", "i": "ヒィ", "u": "ヒュ", "e": "ヒェ", "o": "ヒョ"},
    "by": {"a": "ビャ", "i": "ビィ", "u": "ビュ", "e": "ビェ", "o": "ビョ"},
    "py": {"a": "ピャ", "i": "ピィ", "u": "ピュ", "e": "ピェ", "o": "ピョ"},
    "my": {"a": "ミャ", "i": "ミィ", "u": "ミュ", "e": "ミェ", "o": "ミョ"},
    "ry": {"a": "リャ", "i": "リィ", "u": "リュ", "e": "リェ", "o": "リョ"},
    "f":  {"a": "ファ", "i": "フィ", "u": "フ", "e": "フェ", "o": "フォ"},
    "v":  {"a": "ヴァ", "i": "ヴィ", "u": "ヴ", "e": "ヴェ", "o": "ヴォ"},
}


def _kana(consonant, vowel, prev_vowel):
    if vowel == "cl":
        return "ッ"
    if vowel == "N":
        return "ン"
    v = vowel.lower()
    if consonant is None:
        if prev_vowel is not None and prev_vowel.lower() == v:
            return "ー"
        return _KANA_ROWS[""][v]
    return _KANA_ROWS.get(consonant, _KANA_ROWS[""])[v]


def _pitch_pattern(accent, n):
    """東京式の型を VOICEVOX の pitch 値（表示用）に写す。高=5.9 / 低=5.3。"""
    high, low = 5.9, 5.3
    if n == 0:
        return []
    if accent <= 1:
        return [high] + [low] * (n - 1)
    if accent >= n:
        return [low] + [high] * (n - 1)
    return [low] + [high] * (accent - 1) + [low] * (n - accent)


def analyze(text):
    """テキスト → アクセント句のリスト。

    各句: {"moras": [{"consonant": str|None, "vowel": str, "kana": str}],
           "accent": int, "pause": bool}
    accent は VOICEVOX 式（そのモーラの直後で下がる、1始まり。平板はモーラ数）。
    """
    labels = pyopenjtalk.extract_fullcontext(text)
    phrases = []
    moras = []
    pending_cons = None
    phrase_len = None
    phrase_accent = 0
    prev_vowel = None

    def flush_phrase(pause=False):
        nonlocal moras, prev_vowel
        if moras:
            acc = phrase_accent if phrase_accent > 0 else len(moras)
            phrases.append({"moras": moras, "accent": acc, "pause": pause})
            moras = []
        prev_vowel = None

    for lab in labels:
        m = _PH_RE.search(lab.split("/A:")[0])
        if not m:
            continue
        ph = m.group(1)
        if ph == "sil":
            continue
        if ph == "pau":
            flush_phrase(pause=True)
            pending_cons = None
            continue
        fm = _F_RE.search(lab)
        if fm:
            phrase_len = int(fm.group(1))
            phrase_accent = int(fm.group(2))
        if ph == "cl" or ph == "N":
            moras.append({"consonant": None, "vowel": ph,
                          "kana": _kana(None, ph, prev_vowel)})
            prev_vowel = None
        elif ph in VOWELS:
            moras.append({"consonant": pending_cons, "vowel": ph,
                          "kana": _kana(pending_cons, ph, prev_vowel)})
            prev_vowel = ph
            pending_cons = None
        else:
            pending_cons = ph
            continue
        if phrase_len is not None and len(moras) >= phrase_len:
            flush_phrase()
            phrase_len = None
    flush_phrase()
    return phrases


BASE_CONS_LEN = 0.07
BASE_VOWEL_LEN = 0.09


def build_query(text, sample_rate=22050):
    """analyze の結果を VOICEVOX 形式の AudioQuery dict にする。"""
    phrases = analyze(text)
    out_phrases = []
    kana_all = []
    for ph in phrases:
        pitches = _pitch_pattern(ph["accent"], len(ph["moras"]))
        moras = []
        for mora, pitch in zip(ph["moras"], pitches):
            moras.append({
                "text": mora["kana"],
                "consonant": mora["consonant"],
                "consonant_length": BASE_CONS_LEN if mora["consonant"] else None,
                "vowel": mora["vowel"],
                "vowel_length": BASE_VOWEL_LEN,
                "pitch": pitch,
            })
            kana_all.append(mora["kana"])
        pause_mora = None
        if ph["pause"]:
            pause_mora = {
                "text": "、", "consonant": None, "consonant_length": None,
                "vowel": "pau", "vowel_length": 0.25, "pitch": 0.0,
            }
            kana_all.append("、")
        out_phrases.append({
            "moras": moras,
            "accent": ph["accent"],
            "pause_mora": pause_mora,
            "is_interrogative": False,
        })
    return {
        "accent_phrases": out_phrases,
        "speedScale": 1.0,
        "pitchScale": 0.0,
        "intonationScale": 1.0,
        "volumeScale": 1.0,
        "prePhonemeLength": 0.1,
        "postPhonemeLength": 0.1,
        "outputSamplingRate": sample_rate,
        "outputStereo": False,
        "kana": "".join(kana_all),
    }


def query_to_tokens(query):
    """AudioQuery → (token_ids, duration_scales)。仕様 §2/§5 の写像。"""
    def clamp(x, lo=0.3, hi=3.0):
        return max(lo, min(hi, x))

    speed = float(query.get("speedScale", 1.0)) or 1.0
    tokens = [SYMBOL_ID["pau"]]
    durs = [clamp(float(query.get("prePhonemeLength", 0.1)) / BASE_VOWEL_LEN)]
    for phrase in query["accent_phrases"]:
        for mora in phrase["moras"]:
            if mora.get("consonant"):
                tokens.append(SYMBOL_ID[mora["consonant"]])
                durs.append(clamp((mora.get("consonant_length") or BASE_CONS_LEN) / BASE_CONS_LEN))
            tokens.append(SYMBOL_ID[mora["vowel"]])
            durs.append(clamp((mora.get("vowel_length") or BASE_VOWEL_LEN) / BASE_VOWEL_LEN))
        pm = phrase.get("pause_mora")
        if pm:
            tokens.append(SYMBOL_ID["pau"])
            durs.append(clamp((pm.get("vowel_length") or 0.25) / BASE_VOWEL_LEN))
    tokens.append(SYMBOL_ID["pau"])
    durs.append(clamp(float(query.get("postPhonemeLength", 0.1)) / BASE_VOWEL_LEN))
    durs = [d / speed for d in durs]
    return tokens, durs
