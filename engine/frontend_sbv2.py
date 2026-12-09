"""SBV2 方式フロントエンド（自前再実装）。

正規化済みテキストから (phones, tones, word2ph) を作る g2p と、
DeBERTa 日本語文字トークナイザ（語彙ファイルに基づく文字単位分割）を提供する。
挙動仕様は Style-Bert-VITS2 の日本語 g2p の振る舞いを観測して再現したもので、
参照コードの文章は複製していない。

依存: pyopenjtalk, num2words
"""
import re
import unicodedata
from pathlib import Path

import pyopenjtalk
from num2words import num2words

PUNCTUATIONS = ["!", "?", "…", ",", ".", "'", "-"]

# ---------------------------------------------------------------- 正規化

_REPLACE_MAP = {
    "：": ",", "；": ",", "，": ",", "。": ".", "！": "!", "？": "?",
    "\n": ".", "．": ".", "…": "...", "···": "...", "・・・": "...",
    "·": ",", "・": ",", "、": ",", "$": ".",
    "“": "'", "”": "'", '"': "'", "‘": "'", "’": "'",
    "（": "'", "）": "'", "(": "'", ")": "'",
    "《": "'", "》": "'", "【": "'", "】": "'", "[": "'", "]": "'",
    "「": "'", "」": "'",
    "˗": "-", "‐": "-", "‒": "-", "–": "-", "—": "-", "―": "-",
    "⁃": "-", "−": "-", "⎯": "-", "⏤": "-", "─": "-", "━": "-",
    "⸺": "-", "⸻": "-",
}
_REPLACE_PATTERN = re.compile("|".join(re.escape(p) for p in _REPLACE_MAP))
_CLEANUP_PATTERN = re.compile(
    r"[^\u3040-\u309F\u30A0-\u30FF\u4E00-\u9FFF\u3400-\u4DBF\u3005"
    r"\u0041-\u005A\u0061-\u007A\uFF21-\uFF3A\uFF41-\uFF5A"
    r"\u0370-\u03FF\u1F00-\u1FFF" + "".join(PUNCTUATIONS) + r"]+"
)
_CURRENCY_MAP = {"$": "ドル", "¥": "円", "£": "ポンド", "€": "ユーロ"}
_CURRENCY_PATTERN = re.compile(r"([$¥£€])([0-9.]*[0-9])")
_NUMBER_PATTERN = re.compile(r"[0-9]+(\.[0-9]+)?")
_NUMBER_SEP_PATTERN = re.compile(r"[0-9]{1,3}(,[0-9]{3})+")


def replace_punctuation(text: str) -> str:
    replaced = _REPLACE_PATTERN.sub(lambda x: _REPLACE_MAP[x.group()], text)
    return _CLEANUP_PATTERN.sub("", replaced)


def _numbers_to_words(text: str) -> str:
    res = _NUMBER_SEP_PATTERN.sub(lambda m: m[0].replace(",", ""), text)
    res = _CURRENCY_PATTERN.sub(
        lambda m: m[2] + _CURRENCY_MAP.get(m[1], m[1]), res
    )
    res = _NUMBER_PATTERN.sub(lambda m: num2words(m[0], lang="ja"), res)
    return res


def normalize_text(text: str) -> str:
    res = unicodedata.normalize("NFKC", text)
    res = _numbers_to_words(res)
    res = res.replace("~", "ー").replace("～", "ー").replace("〜", "ー")
    res = replace_punctuation(res)
    res = res.replace("\u3099", "").replace("\u309a", "")
    return res


# ---------------------------------------------------------------- モーラ表
# カタカナ表記 -> (子音, 母音)。OpenJTalk のモーラ体系に基づく対応データ。
# 「ン」は (None, "N")、「ッ」は (None, "q") として扱う。

def _build_mora_table():
    rows = [
        (None, "アイウエオ"),
        ("k", "カキクケコ"), ("g", "ガギグゲゴ"),
        ("s", "サシスセソ"), ("z", "ザジズゼゾ"),
        ("t", "タチツテト"), ("d", "ダヂヅデド"),
        ("n", "ナニヌネノ"),
        ("h", "ハヒフヘホ"), ("b", "バビブベボ"), ("p", "パピプペポ"),
        ("m", "マミムメモ"),
        ("y", "ヤイユエヨ"),
        ("r", "ラリルレロ"),
        ("w", "ワヰウヱヲ"),
    ]
    table = {}
    vowels = "aiueo"
    for cons, kanas in rows:
        for kana, vowel in zip(kanas, vowels):
            table[kana] = (cons, vowel)
    table.update({
        "シ": ("sh", "i"), "ジ": ("j", "i"), "チ": ("ch", "i"),
        "ツ": ("ts", "u"), "フ": ("f", "u"), "ヂ": ("j", "i"), "ヅ": ("z", "u"),
        "ウ": (None, "u"), "イ": (None, "i"), "エ": (None, "e"), "ヰ": (None, "i"),
        "ヱ": (None, "e"), "ヲ": (None, "o"),
        "ン": (None, "N"), "ッ": (None, "q"),
    })
    yoon = {
        "キャ": ("ky", "a"), "キュ": ("ky", "u"), "キョ": ("ky", "o"), "キェ": ("ky", "e"),
        "ギャ": ("gy", "a"), "ギュ": ("gy", "u"), "ギョ": ("gy", "o"), "ギェ": ("gy", "e"),
        "シャ": ("sh", "a"), "シュ": ("sh", "u"), "ショ": ("sh", "o"), "シェ": ("sh", "e"),
        "ジャ": ("j", "a"), "ジュ": ("j", "u"), "ジョ": ("j", "o"), "ジェ": ("j", "e"),
        "チャ": ("ch", "a"), "チュ": ("ch", "u"), "チョ": ("ch", "o"), "チェ": ("ch", "e"),
        "ニャ": ("ny", "a"), "ニュ": ("ny", "u"), "ニョ": ("ny", "o"), "ニェ": ("ny", "e"),
        "ヒャ": ("hy", "a"), "ヒュ": ("hy", "u"), "ヒョ": ("hy", "o"), "ヒェ": ("hy", "e"),
        "ビャ": ("by", "a"), "ビュ": ("by", "u"), "ビョ": ("by", "o"), "ビェ": ("by", "e"),
        "ピャ": ("py", "a"), "ピュ": ("py", "u"), "ピョ": ("py", "o"), "ピェ": ("py", "e"),
        "ミャ": ("my", "a"), "ミュ": ("my", "u"), "ミョ": ("my", "o"), "ミェ": ("my", "e"),
        "リャ": ("ry", "a"), "リュ": ("ry", "u"), "リョ": ("ry", "o"), "リェ": ("ry", "e"),
        "ティ": ("t", "i"), "テャ": ("ty", "a"), "テュ": ("ty", "u"), "テョ": ("ty", "o"),
        "ディ": ("d", "i"), "デャ": ("dy", "a"), "デュ": ("dy", "u"), "デョ": ("dy", "o"),
        "トゥ": ("t", "u"), "ドゥ": ("d", "u"),
        "ツァ": ("ts", "a"), "ツィ": ("ts", "i"), "ツェ": ("ts", "e"), "ツォ": ("ts", "o"),
        "ファ": ("f", "a"), "フィ": ("f", "i"), "フェ": ("f", "e"), "フォ": ("f", "o"),
        "ヴァ": ("v", "a"), "ヴィ": ("v", "i"), "ヴ": ("v", "u"), "ヴェ": ("v", "e"), "ヴォ": ("v", "o"),
        "ウィ": ("w", "i"), "ウェ": ("w", "e"), "ウォ": ("w", "o"),
        "イェ": ("y", "e"), "スィ": ("s", "i"), "ズィ": ("z", "i"),
        "クヮ": ("kw", "a"), "グヮ": ("gw", "a"),
        "ヴャ": ("by", "a"), "ヴュ": ("by", "u"), "ヴョ": ("by", "o"),
    }
    table.update(yoon)
    table.update({
        "ァ": (None, "a"), "ィ": (None, "i"), "ゥ": (None, "u"),
        "ェ": (None, "e"), "ォ": (None, "o"),
        "ャ": ("y", "a"), "ュ": ("y", "u"), "ョ": ("y", "o"),
        "ヮ": ("w", "a"), "ヶ": ("k", "e"),
    })
    return table


MORA_KATA_TO_PHONEMES = _build_mora_table()
VOWELS = {"a", "i", "u", "e", "o", "N"}

_MORA_PATTERN = re.compile(
    "|".join(
        map(re.escape, sorted(MORA_KATA_TO_PHONEMES.keys(), key=len, reverse=True))
    )
)
_KATAKANA_PATTERN = re.compile(r"[\u30A0-\u30FF]+")
_LONG_PATTERN = re.compile(r"(\w)(ー*)")


def _kata_to_phoneme_list(text: str) -> list[str]:
    if set(text).issubset(set(PUNCTUATIONS)):
        return list(text)
    if _KATAKANA_PATTERN.fullmatch(text) is None:
        raise ValueError(f"Input must be katakana only: {text}")

    def mora2phonemes(mora: str) -> str:
        consonant, vowel = MORA_KATA_TO_PHONEMES[mora]
        if consonant is None:
            return f" {vowel}"
        return f" {consonant} {vowel}"

    spaced = _MORA_PATTERN.sub(lambda m: mora2phonemes(m.group()), text)
    spaced = _LONG_PATTERN.sub(
        lambda m: m.group(1) + (" " + m.group(1)) * len(m.group(2)), spaced
    )
    return spaced.strip().split(" ")


def _handle_long(sep_phonemes: list[list[str]]) -> list[list[str]]:
    for i in range(len(sep_phonemes)):
        if len(sep_phonemes[i]) == 0:
            continue
        if sep_phonemes[i][0] == "ー":
            if i != 0:
                prev = sep_phonemes[i - 1][-1]
                sep_phonemes[i][0] = prev if prev in VOWELS else "-"
            else:
                sep_phonemes[i][0] = "-"
        if "ー" in sep_phonemes[i]:
            for j in range(len(sep_phonemes[i])):
                if sep_phonemes[i][j] == "ー":
                    sep_phonemes[i][j] = sep_phonemes[i][j - 1][-1]
    return sep_phonemes


# ---------------------------------------------------------------- 韻律

_P3 = re.compile(r"-(.*?)\+")
_A1 = re.compile(r"/A:([0-9\-]+)\+")
_A2 = re.compile(r"\+(\d+)\+")
_A3 = re.compile(r"\+(\d+)/")
_E3 = re.compile(r"!(\d+)_")
_F1 = re.compile(r"/F:(\d+)_")


def _num(pattern, s):
    m = pattern.search(s)
    return -50 if m is None else int(m.group(1))


def _g2p_prosody(text: str) -> list[str]:
    """フルコンテキストラベルから音素＋韻律記号列を作る（ESPnet 系の方式）。"""
    labels = pyopenjtalk.make_label(pyopenjtalk.run_frontend(text))
    n_labels = len(labels)
    phones = []
    for n in range(n_labels):
        lab = labels[n]
        p3 = _P3.search(lab).group(1)
        if p3 in "AEIOU":
            p3 = p3.lower()
        if p3 == "sil":
            assert n == 0 or n == n_labels - 1
            if n == 0:
                phones.append("^")
            else:
                e3 = _num(_E3, lab)
                if e3 == 0:
                    phones.append("$")
                elif e3 == 1:
                    phones.append("?")
            continue
        if p3 == "pau":
            phones.append("_")
            continue
        phones.append(p3)
        a1 = _num(_A1, lab)
        a2 = _num(_A2, lab)
        a3 = _num(_A3, lab)
        f1 = _num(_F1, lab)
        a2_next = _num(_A2, labels[n + 1])
        if a3 == 1 and a2_next == 1 and p3 in "aeiouAEIOUNcl":
            phones.append("#")
        elif a1 == 0 and a2_next == a2 + 1 and a2 != f1:
            phones.append("]")
        elif a2 == 1 and a2_next == 2:
            phones.append("[")
    return phones


def _fix_phone_tone(phone_tone_list):
    tone_values = set(tone for _, tone in phone_tone_list)
    if len(tone_values) == 1:
        assert tone_values == {0}, tone_values
        return phone_tone_list
    if len(tone_values) == 2:
        if tone_values == {0, 1}:
            return phone_tone_list
        if tone_values == {-1, 0}:
            return [(p, 0 if t == -1 else 1) for p, t in phone_tone_list]
        raise ValueError(f"Unexpected tone values: {tone_values}")
    raise ValueError(f"Unexpected tone values: {tone_values}")


def _phone_tone_wo_punct(text: str):
    prosodies = _g2p_prosody(text)
    result = []
    current_phrase = []
    current_tone = 0
    for i, letter in enumerate(prosodies):
        if letter == "^":
            assert i == 0, "Unexpected ^"
        elif letter in ("$", "?", "_", "#"):
            result.extend(_fix_phone_tone(current_phrase))
            if letter in ("$", "?"):
                assert i == len(prosodies) - 1, f"Unexpected {letter}"
            current_phrase = []
            current_tone = 0
        elif letter == "[":
            current_tone += 1
        elif letter == "]":
            current_tone -= 1
        else:
            if letter == "cl":
                letter = "q"
            current_phrase.append((letter, current_tone))
    return result


# ---------------------------------------------------------------- 単語分割と読み

class YomiError(Exception):
    pass


def text_to_sep_kata(norm_text: str, raise_yomi_error: bool = False):
    parsed = pyopenjtalk.run_frontend(norm_text)
    sep_text, sep_kata = [], []
    for parts in parsed:
        word = replace_punctuation(parts["string"])
        yomi = parts["pron"].replace("’", "")
        assert yomi != "", f"Empty yomi: {word}"
        if yomi == "、":
            if not set(word).issubset(set(PUNCTUATIONS)):
                if raise_yomi_error:
                    raise YomiError(f"Cannot read: {word} in:\n{norm_text}")
                yomi = "'" * len(word)
            else:
                yomi = word
        elif yomi == "？":
            assert word == "?", f"yomi `？` comes from: {word}"
            yomi = "?"
        sep_text.append(word)
        sep_kata.append(yomi)
    return sep_text, sep_kata


# ---------------------------------------------------------------- トークナイザ

class CharTokenizer:
    """DeBERTa 日本語（文字単位 wwm）語彙に基づく文字トークナイザ。

    語彙ファイルの各行が1トークン。未知文字は [UNK] に落とす。
    """

    def __init__(self, vocab_path):
        lines = Path(vocab_path).read_text(encoding="utf-8").splitlines()
        self.token_to_id = {tok: i for i, tok in enumerate(lines)}
        self.id_to_token = {i: tok for tok, i in self.token_to_id.items()}
        self.cls_id = self.token_to_id["[CLS]"]
        self.sep_id = self.token_to_id["[SEP]"]
        self.unk_id = self.token_to_id["[UNK]"]

    def tokenize(self, text: str) -> list[str]:
        return [ch if ch in self.token_to_id else "[UNK]" for ch in text]

    def encode(self, text: str) -> list[int]:
        ids = [self.token_to_id[t] for t in self.tokenize(text)]
        return [self.cls_id] + ids + [self.sep_id]


_default_tokenizer = None


def load_tokenizer(vocab_path) -> CharTokenizer:
    global _default_tokenizer
    if _default_tokenizer is None:
        _default_tokenizer = CharTokenizer(vocab_path)
    return _default_tokenizer


# ---------------------------------------------------------------- g2p 本体

def _align_tones(phones_with_punct, phone_tone_list):
    result = []
    tone_index = 0
    for phone in phones_with_punct:
        if tone_index >= len(phone_tone_list):
            result.append((phone, 0))
        elif phone == phone_tone_list[tone_index][0]:
            result.append((phone, phone_tone_list[tone_index][1]))
            tone_index += 1
        elif phone in PUNCTUATIONS:
            result.append((phone, 0))
        else:
            raise ValueError(f"Unexpected phone: {phone}")
    return result


def _distribute_phone(n_phone: int, n_word: int) -> list[int]:
    phones_per_word = [0] * n_word
    for _ in range(n_phone):
        min_index = phones_per_word.index(min(phones_per_word))
        phones_per_word[min_index] += 1
    return phones_per_word


def g2p(norm_text: str, tokenizer: CharTokenizer, use_jp_extra: bool = True,
        raise_yomi_error: bool = False):
    """正規化済みテキスト -> (phones, tones, word2ph)。前後に "_" を付ける。"""
    phone_tone_wo_punct = _phone_tone_wo_punct(norm_text)
    sep_text, sep_kata = text_to_sep_kata(
        norm_text, raise_yomi_error=raise_yomi_error
    )
    sep_phonemes = _handle_long([_kata_to_phoneme_list(k) for k in sep_kata])

    phone_w_punct = []
    for phs in sep_phonemes:
        phone_w_punct += phs

    phone_tone_list = _align_tones(phone_w_punct, phone_tone_wo_punct)

    sep_tokenized = []
    for word in sep_text:
        if word not in PUNCTUATIONS:
            sep_tokenized.append(tokenizer.tokenize(word))
        else:
            sep_tokenized.append([word])

    word2ph = []
    for token, phoneme in zip(sep_tokenized, sep_phonemes):
        word2ph += _distribute_phone(len(phoneme), len(token))

    phone_tone_list = [("_", 0)] + phone_tone_list + [("_", 0)]
    word2ph = [1] + word2ph + [1]

    phones = [p for p, _ in phone_tone_list]
    tones = [t for _, t in phone_tone_list]
    assert len(phones) == sum(word2ph), f"{len(phones)} != {sum(word2ph)}"
    if not use_jp_extra:
        phones = ["n" if p == "N" else p for p in phones]
    return phones, tones, word2ph
