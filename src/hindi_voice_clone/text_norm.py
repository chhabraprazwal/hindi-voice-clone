"""Devanagari & Sanskrit text normalization for `facebook/mms-tts-hin` (72-token vocab)."""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

# Exact 72-character vocabulary of `facebook/mms-tts-hin` (`vocab.json`)
MMS_HIN_ALLOWED_CHARS: frozenset[str] = frozenset(
    {
        " ",
        "'",
        "-",
        "0",
        "1",
        "2",
        "3",
        "4",
        "8",
        "_",
        "`",
        "\u200d",
        "ँ",
        "ं",
        "ः",
        "अ",
        "आ",
        "इ",
        "ई",
        "उ",
        "ऊ",
        "ए",
        "ऐ",
        "ऑ",
        "ओ",
        "औ",
        "क",
        "ख",
        "ग",
        "घ",
        "च",
        "छ",
        "ज",
        "झ",
        "ञ",
        "ट",
        "ठ",
        "ड",
        "ढ",
        "ण",
        "त",
        "थ",
        "द",
        "ध",
        "न",
        "प",
        "फ",
        "ब",
        "भ",
        "म",
        "य",
        "र",
        "ल",
        "व",
        "श",
        "ष",
        "स",
        "ह",
        "़",
        "ा",
        "ि",
        "ी",
        "ु",
        "ू",
        "ृ",
        "ॅ",
        "े",
        "ै",
        "ॉ",
        "ो",
        "ौ",
        "्",
    }
)

# Explicit NFC-precomposed nukta codepoints U+0958..U+095F -> <base> + U+093C
_NUKTA_DECOMP_MAP: dict[str, str] = {
    "\u0958": "क\u093c",  # क़
    "\u0959": "ख\u093c",  # ख़
    "\u095a": "ग\u093c",  # ग़
    "\u095b": "ज\u093c",  # ज़
    "\u095c": "ड\u093c",  # ड़
    "\u095d": "ढ\u093c",  # ढ़
    "\u095e": "फ\u093c",  # फ़
    "\u095f": "य\u093c",  # य़
}

_DEVANAGARI_TO_ASCII_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")

# Compact Hindi 0-99 word table for exact Indian number expansion
_HINDI_ONES_TENS: tuple[str, ...] = (
    "शून्य", "एक", "दो", "तीन", "चार", "पांच", "छह", "सात", "आठ", "नौ",
    "दस", "ग्यारह", "बारह", "तेरह", "चौदह", "पंद्रह", "सोलह", "सत्रह", "अठारह", "उन्नीस",
    "बीस", "इक्कीस", "बाईस", "तेईस", "चौबीस", "पच्चीस", "छब्बीस", "सत्ताईस", "अट्ठाईस", "उनतीस",
    "तीस", "इकतीस", "बत्तीस", "तैंतीस", "चौंतीस", "पैंतीस", "छत्तीस", "सैंतीस", "अड़तीस", "उनतालीस",
    "चालीस", "इकतालीस", "बयालीस", "तैंतालीस", "चवालीस", "पैंतालीस", "छियालीस", "सैंतालीस", "अड़तालीस", "उनचास",
    "पचास", "इक्यावन", "बावन", "तिरपन", "चौवन", "पचपन", "छप्पन", "सत्तावन", "अट्ठावन", "उनसठ",
    "साठ", "इकसठ", "बासठ", "तिरसठ", "चौंसठ", "पैंसठ", "छियासठ", "सड़सठ", "अड़सठ", "उनहत्तर",
    "सत्तर", "इकहत्तर", "बहत्तर", "तिहत्तर", "चौहत्तर", "पचहत्तर", "छिहत्तर", "सतहत्तर", "अठहत्तर", "उन्यासी",
    "अस्सी", "इक्यासी", "बयासी", "तिरासी", "चौरासी", "पचासी", "छियासी", "सत्तासी", "अट्ठासी", "नवासी",
    "नब्बे", "इक्यानवे", "बानवे", "तिरानवे", "चौरानवे", "पचानवे", "छियानवे", "सत्तानवे", "अट्ठानवे", "निन्यानवे",
)

DEFAULT_PRONUNCIATION_LEXICON: dict[str, str] = {
    "सोऽहम्": "सोअहम्",
    "कोऽहम्": "कोअहम्",
    "शिवोऽहम्": "शिवोअहम्",
    "तत्त्वमसि": "तत्वमसि",
    "प्रणिपात": "प्रणिपात",
    "सत्यमेव": "सत्यमेव",
    "ब्रह्म": "ब्रह्म",
    "आत्मन्": "आत्मन्",
    "शान्तिः": "शान्तिः",
    "नमः": "नमः",
}

LATIN_WORD_MAP: dict[str, str] = {
    "youtube": "यूट्यूब",
    "shorts": "शॉर्ट्स",
    "short": "शॉर्ट",
    "subscribe": "सब्सक्राइब",
    "like": "लाइक",
    "share": "शेयर",
    "comment": "कमेंट",
    "video": "वीडियो",
    "audio": "ऑडियो",
    "channel": "चैनल",
    "podcast": "पॉडकास्ट",
    "ai": "ए आई",
    "tts": "टी टी एस",
    "gpu": "जी पी यू",
    "vram": "वी रैम",
    "hindi": "हिंदी",
    "sanskrit": "संस्कृत",
    "mantra": "मंत्र",
    "shloka": "श्लोक",
    "part": "पार्ट",
    "episode": "एपिसोड",
}

_LATIN_DIGRAPHS: tuple[tuple[str, str], ...] = (
    ("chh", "छ"),
    ("kh", "ख"),
    ("gh", "घ"),
    ("ch", "च"),
    ("jh", "झ"),
    ("th", "थ"),
    ("dh", "ध"),
    ("ph", "फ"),
    ("bh", "भ"),
    ("sh", "श"),
    ("ng", "ंग"),
    ("aa", "आ"),
    ("ee", "ई"),
    ("oo", "ऊ"),
    ("ai", "ऐ"),
    ("au", "औ"),
)

_LATIN_SINGLES: dict[str, str] = {
    "a": "अ",
    "b": "ब",
    "c": "क",
    "d": "द",
    "e": "ए",
    "f": "फ\u093c",
    "g": "ग",
    "h": "ह",
    "i": "इ",
    "j": "ज",
    "k": "क",
    "l": "ल",
    "m": "म",
    "n": "न",
    "o": "ओ",
    "p": "प",
    "q": "क\u093c",
    "r": "र",
    "s": "स",
    "t": "त",
    "u": "उ",
    "v": "व",
    "w": "व",
    "x": "क्स",
    "y": "य",
    "z": "ज\u093c",
}

_NUMBER_PATTERN = re.compile(
    r"(?:(?<![A-Za-z0-9\u0966-\u096f\u0900-\u0963\u0966-\u097f-])(-))?"
    r"(?<![A-Za-z0-9\u0966-\u096f])"
    r"([0-9\u0966-\u096f]{1,3}(?:,[0-9\u0966-\u096f]{2,3})+|[0-9\u0966-\u096f]+)"
    r"(?:\.([0-9\u0966-\u096f]+))?"
    r"(?:\s*(%))?"
)

_CLAUSE_SPLIT_PATTERN = re.compile(r"(\n\s*\n+|॥|[।.?!]|[,;:—]|\n)")
_VEDIC_AND_ZWNJ_PATTERN = re.compile(r"[\u0951-\u0954\u1cd0-\u1cff\u200c]")
_CLAUSE_PUNCT_CHARS = set(",;:—।॥.?!")


@dataclass(slots=True)
class TextClause:
    """Single normalized synthesis clause with trailing pause metadata."""

    text: str
    pause_after_ms: int
    boundary_type: str


def _int_to_hindi_words(n: int) -> str:
    if n < 0:
        return "माइनस " + _int_to_hindi_words(-n)
    if n < 100:
        return _HINDI_ONES_TENS[n]
    if n > 99_99_99_999:
        return " ".join(_HINDI_ONES_TENS[int(ch)] for ch in str(n))

    parts: list[str] = []
    crore = n // 1_00_00_000
    n %= 1_00_00_000
    lakh = n // 1_00_000
    n %= 1_00_000
    thousand = n // 1_000
    n %= 1_000
    hundred = n // 100
    rem = n % 100

    if crore:
        parts.append(f"{_int_to_hindi_words(crore)} करोड़")
    if lakh:
        parts.append(f"{_int_to_hindi_words(lakh)} लाख")
    if thousand:
        parts.append(f"{_int_to_hindi_words(thousand)} हज\u093cार")
    if hundred:
        parts.append(f"{_HINDI_ONES_TENS[hundred]} सौ")
    if rem:
        parts.append(_HINDI_ONES_TENS[rem])
    return " ".join(parts)


def expand_numbers_and_symbols(text: str) -> str:
    """Expand ASCII/Devanagari integers, comma-grouped numbers, negatives, decimals, and `%`."""

    def _replace(match: re.Match[str]) -> str:
        sign, int_raw, frac_raw, pct = (
            match.group(1),
            match.group(2),
            match.group(3),
            match.group(4),
        )
        int_ascii = int_raw.translate(_DEVANAGARI_TO_ASCII_DIGITS).replace(",", "")
        if not int_ascii.isdigit():
            return match.group(0)
        spoken = _int_to_hindi_words(int(int_ascii))
        if frac_raw:
            frac_ascii = frac_raw.translate(_DEVANAGARI_TO_ASCII_DIGITS)
            frac_words = " ".join(_HINDI_ONES_TENS[int(d)] for d in frac_ascii)
            spoken = f"{spoken} दशमलव {frac_words}"
        if sign == "-":
            spoken = f"माइनस {spoken}"
        if pct:
            spoken = f"{spoken} प्रतिशत"
        return spoken

    expanded = _NUMBER_PATTERN.sub(_replace, text)
    # Handle standalone '%' not immediately preceded by a number
    expanded = expanded.replace("%", " प्रतिशत ")
    return expanded


def _transliterate_latin_token(token: str) -> str:
    lower = token.lower()
    if lower in LATIN_WORD_MAP:
        return LATIN_WORD_MAP[lower]

    out: list[str] = []
    i = 0
    while i < len(lower):
        matched = False
        for dg, dev in _LATIN_DIGRAPHS:
            if lower.startswith(dg, i):
                out.append(dev)
                i += len(dg)
                matched = True
                break
        if matched:
            continue
        ch = lower[i]
        if ch in _LATIN_SINGLES:
            out.append(_LATIN_SINGLES[ch])
        i += 1
    return "".join(out)


def load_pronunciation_lexicon(lexicon_path: str | Path | None) -> dict[str, str]:
    """Load an optional JSON pronunciation override dictionary."""
    merged = dict(DEFAULT_PRONUNCIATION_LEXICON)
    if lexicon_path is None:
        return merged
    path = Path(lexicon_path)
    if not path.is_file():
        raise FileNotFoundError(f"Pronunciation lexicon not found: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Pronunciation lexicon must be a JSON object: {path}")
    for k, v in data.items():
        if isinstance(k, str) and isinstance(v, str):
            merged[unicodedata.normalize("NFC", k)] = unicodedata.normalize("NFC", v)
    return merged


def _apply_lexicon(
    text: str,
    lexicon: dict[str, str],
    placeholder_map: dict[str, str] | None = None,
    sentinel_prefix: str = "\ue000LEX",
    sentinel_suffix: str = "\ue001",
) -> str:
    """Apply lexicon in a single non-recursive pass so replacements are never re-expanded."""
    keys = [k for k in sorted(lexicon, key=len, reverse=True) if k]
    if not keys:
        return text
    # Exclude Devanagari danda/double-danda (U+0964, U+0965) from word chars.
    word_char = r"\u0900-\u0963\u0966-\u097fA-Za-z0-9"
    alternation = "|".join(re.escape(k) for k in keys)
    pattern = re.compile(rf"(?<![{word_char}])(?:{alternation})(?![{word_char}])")

    def _sub(match: re.Match[str]) -> str:
        replacement = lexicon[match.group(0)]
        if placeholder_map is None:
            return replacement
        idx = len(placeholder_map)
        # Encode index using letters only so number expansion/latin handling never touches it
        alpha_id = "".join(chr(ord("A") + int(d)) for d in str(idx))
        token = f"{sentinel_prefix}{alpha_id}{sentinel_suffix}"
        placeholder_map[token] = replacement
        return token

    return pattern.sub(_sub, text)


def _map_absent_devanagari(text: str) -> str:
    # Decompose U+0958..U+095F explicitly to base + nukta
    for precomposed, decomposed in _NUKTA_DECOMP_MAP.items():
        if precomposed in text:
            text = text.replace(precomposed, decomposed)

    # Contextual ङ before velars -> anusvara, remaining ङ -> ंग
    text = re.sub(r"ङ्(?=[कखगघ])", "ं", text)
    text = text.replace("ङ", "ंग")

    # Absent vowels & Sanskrit letters
    text = text.replace("ऋ", "रि")
    text = text.replace("ॠ", "री")
    text = text.replace("ऌ", "लृ")
    text = text.replace("ॡ", "लृ")
    text = text.replace("ळ", "ल")
    text = text.replace("ॐ", "ओम्")
    text = text.replace("ऍ", "ए")
    text = text.replace("ऎ", "ए")
    text = text.replace("ऒ", "ओ")

    # Avagraha in sandhi (lexicon already handled explicit exceptions like सोऽहम्)
    text = text.replace("ऽ", "")

    # Strip Vedic accents and ZWNJ
    text = _VEDIC_AND_ZWNJ_PATTERN.sub("", text)
    return text


def _filter_to_vocab(text: str, keep_chars: set[str] | frozenset[str] = frozenset()) -> str:
    allowed = MMS_HIN_ALLOWED_CHARS | keep_chars
    cleaned_chars = [ch if ch in allowed else " " for ch in text]
    return "".join(cleaned_chars)


def normalize_devanagari_text(
    text: str,
    lexicon: dict[str, str] | None = None,
    lexicon_path: str | Path | None = None,
    on_unknown_latin: Literal["transliterate", "strip", "raise"] = "transliterate",
    preserve_punctuation: bool = False,
) -> str:
    """Normalize Hindi/Sanskrit text into `facebook/mms-tts-hin` safe Devanagari."""
    if not text:
        return ""

    # 1. Unicode hygiene
    cleaned = text.lstrip("\ufeff")
    cleaned = cleaned.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = cleaned.replace("“", " ").replace("”", " ").replace('"', " ")
    cleaned = cleaned.replace("‘", "'").replace("’", "'")
    cleaned = cleaned.replace("–", "—")
    cleaned = unicodedata.normalize("NFC", cleaned)

    # 2. Expand numbers & % BEFORE punctuation splitting so commas in 1,00,000 never split clauses
    cleaned = expand_numbers_and_symbols(cleaned)

    # 3. Single-pass lexicon (using non-Latin PUA placeholders so replacements are never double-expanded
    #    and avagraha/ॐ keys match before _map_absent_devanagari, while post-normalization keys also match)
    active_lexicon = (
        dict(lexicon) if lexicon is not None else load_pronunciation_lexicon(lexicon_path)
    )
    placeholder_map: dict[str, str] = {}
    pre_lexicon = {
        unicodedata.normalize("NFC", k): _map_absent_devanagari(unicodedata.normalize("NFC", v))
        for k, v in active_lexicon.items()
        if k
    }
    cleaned = _apply_lexicon(
        cleaned,
        pre_lexicon,
        placeholder_map=placeholder_map,
        sentinel_prefix="\ue000",
        sentinel_suffix="\ue001",
    )

    # 4. Decompose nukta & map absent Devanagari/Sanskrit characters
    cleaned = _map_absent_devanagari(cleaned)

    # 5. Match any remaining lexicon keys whose normalized form changed (e.g. गङ्गा -> गंगा)
    normalized_lexicon = {
        _map_absent_devanagari(unicodedata.normalize("NFC", k)): _map_absent_devanagari(
            unicodedata.normalize("NFC", v)
        )
        for k, v in active_lexicon.items()
        if k
    }
    cleaned = _apply_lexicon(
        cleaned,
        normalized_lexicon,
        placeholder_map=placeholder_map,
        sentinel_prefix="\ue000",
        sentinel_suffix="\ue001",
    )

    # 6. Handle stray Latin / code-switch tokens (before restoring placeholders so Latin in lexicon values
    #    would still get transliterated if present, or restore after? Better restore before Latin step!)
    for token, replacement in placeholder_map.items():
        cleaned = cleaned.replace(token, replacement)

    def _handle_latin(match: re.Match[str]) -> str:
        tok = match.group(0)
        if on_unknown_latin == "raise":
            raise ValueError(f"Unsupported Latin token in Devanagari text: {tok!r}")
        if on_unknown_latin == "strip":
            return " "
        return _transliterate_latin_token(tok)

    cleaned = re.sub(r"[A-Za-z]+", _handle_latin, cleaned)

    # 7. Final character filtering and whitespace normalization
    if preserve_punctuation:
        keep = _CLAUSE_PUNCT_CHARS | {"\n"}
        cleaned = _filter_to_vocab(cleaned, keep_chars=keep)
        # Collapse horizontal whitespace only, preserving newlines for paragraph splits
        cleaned = re.sub(r"[ \t\f\v]+", " ", cleaned)
        cleaned = re.sub(r" *\n *", "\n", cleaned)
        return cleaned.strip()

    cleaned = _filter_to_vocab(cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned.strip()


def validate_vocab_coverage(text: str) -> tuple[bool, list[str]]:
    """Return `(is_valid, unknown_chars)` against the 72-token `mms-tts-hin` vocab."""
    unknown: list[str] = []
    seen: set[str] = set()
    for ch in text:
        if ch not in MMS_HIN_ALLOWED_CHARS and ch not in seen:
            seen.add(ch)
            unknown.append(ch)
    return (len(unknown) == 0, unknown)


def _soft_wrap_clause(clause_text: str, max_chars: int) -> list[str]:
    if len(clause_text) <= max_chars:
        return [clause_text]
    words = clause_text.split(" ")
    chunks: list[str] = []
    current: list[str] = []
    current_len = 0
    for word in words:
        if not word:
            continue
        add_len = len(word) if not current else len(word) + 1
        if current and current_len + add_len > max_chars:
            chunks.append(" ".join(current))
            current = [word]
            current_len = len(word)
        else:
            current.append(word)
            current_len += add_len
    if current:
        chunks.append(" ".join(current))
    return chunks


def _boundary_pause(delim: str | None) -> tuple[int, str]:
    if not delim:
        return 0, "end"
    if "\n\n" in delim or delim == "॥" or (delim.count("\n") >= 2):
        return 520, "paragraph" if "\n" in delim else "double_danda"
    if delim in {"।", ".", "?", "!"}:
        return 340, "sentence"
    if delim in {",", ";", ":", "—"}:
        return 140, "comma"
    if "\n" in delim:
        return 240, "newline"
    return 140, "other"


def split_into_clauses(
    text: str,
    max_chars: int = 180,
    lexicon: dict[str, str] | None = None,
    lexicon_path: str | Path | None = None,
    on_unknown_latin: Literal["transliterate", "strip", "raise"] = "transliterate",
) -> list[TextClause]:
    """Normalize text and split into vocab-clean `TextClause` items with pause durations."""
    if max_chars < 20:
        raise ValueError(f"max_chars must be >= 20 (got {max_chars})")

    pre_norm = normalize_devanagari_text(
        text,
        lexicon=lexicon,
        lexicon_path=lexicon_path,
        on_unknown_latin=on_unknown_latin,
        preserve_punctuation=True,
    )
    if not pre_norm:
        return []

    parts = _CLAUSE_SPLIT_PATTERN.split(pre_norm)
    raw_clauses: list[tuple[str, int, str]] = []
    idx = 0
    while idx < len(parts):
        segment = parts[idx]
        delim = parts[idx + 1] if idx + 1 < len(parts) else None
        idx += 2

        clean_seg = re.sub(r"\s+", " ", _filter_to_vocab(segment)).strip()
        if not clean_seg:
            # Accumulate stronger pause onto previous clause if consecutive delimiters occur
            if raw_clauses and delim:
                prev_text, prev_pause, prev_type = raw_clauses[-1]
                new_pause, new_type = _boundary_pause(delim)
                if new_pause > prev_pause:
                    raw_clauses[-1] = (prev_text, new_pause, new_type)
            continue

        pause_ms, boundary_type = _boundary_pause(delim)
        raw_clauses.append((clean_seg, pause_ms, boundary_type))

    clauses: list[TextClause] = []
    for clean_seg, pause_ms, boundary_type in raw_clauses:
        wrapped = _soft_wrap_clause(clean_seg, max_chars=max_chars)
        for sub_idx, sub_text in enumerate(wrapped):
            is_last = sub_idx == len(wrapped) - 1
            clauses.append(
                TextClause(
                    text=sub_text,
                    pause_after_ms=pause_ms if is_last else 60,
                    boundary_type=boundary_type if is_last else "wrap",
                )
            )
    return clauses


__all__ = [
    "DEFAULT_PRONUNCIATION_LEXICON",
    "LATIN_WORD_MAP",
    "MMS_HIN_ALLOWED_CHARS",
    "TextClause",
    "expand_numbers_and_symbols",
    "load_pronunciation_lexicon",
    "normalize_devanagari_text",
    "split_into_clauses",
    "validate_vocab_coverage",
]
