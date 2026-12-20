"""Unit tests for Devanagari & Sanskrit text normalization (`text_norm.py`)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from hindi_voice_clone.text_norm import (
    MMS_HIN_ALLOWED_CHARS,
    expand_numbers_and_symbols,
    normalize_devanagari_text,
    split_into_clauses,
    validate_vocab_coverage,
)


def test_vocab_inventory_exact_72() -> None:
    assert len(MMS_HIN_ALLOWED_CHARS) == 72
    # Verified absent characters must not be in vocab
    for absent in ("ऋ", "ॠ", "ऌ", "ॡ", "ङ", "ळ", "ॐ", "ऽ", "5", "6", "7", "9", "।", "॥", ",", "."):
        assert absent not in MMS_HIN_ALLOWED_CHARS
    # Precomposed nukta codepoints U+0958..U+095F are absent; base + U+093C is used
    for cp in range(0x0958, 0x0960):
        assert chr(cp) not in MMS_HIN_ALLOWED_CHARS
    assert "़" in MMS_HIN_ALLOWED_CHARS


def test_nukta_decomposition() -> None:
    raw = "क़दम ख़बर ग़ज़ल ज़िंदगी सड़क पढ़ाई फ़ैसला य़"
    norm = normalize_devanagari_text(raw)
    assert norm == "क\u093cदम ख\u093cबर ग\u093cज\u093cल ज\u093cिंदगी सड\u093cक पढ\u093cाई फ\u093cैसला य\u093c"
    for cp in range(0x0958, 0x0960):
        assert chr(cp) not in norm
    ok, unknown = validate_vocab_coverage(norm)
    assert ok and unknown == []


def test_absent_sanskrit_chars_and_avagraha() -> None:
    raw = "ऋषि, ॠ, ऌ, ॡ, ळ, ॐ शान्तिः। गङ्गा, शङ्कर, अङ्ग, वाङ्मय, ङ। कोऽपि सोऽहम्।"
    norm = normalize_devanagari_text(raw)
    assert "रिषि" in norm
    assert "री" in norm
    assert "लृ" in norm
    assert "ओम्" in norm
    assert "गंगा" in norm
    assert "शंकर" in norm
    assert "अंग" in norm
    # Sandhi avagraha stripped without breaking word; lexicon handles सोऽहम्
    assert "कोपि" in norm
    assert "सोअहम्" in norm
    # Vedic accents & ZWNJ stripped
    vedic = "अग्नि\u0951मीळे\u200c पुरो\u0952हितम्"
    vedic_norm = normalize_devanagari_text(vedic)
    assert "\u0951" not in vedic_norm
    assert "\u200c" not in vedic_norm
    ok, unknown = validate_vocab_coverage(norm + " " + vedic_norm)
    assert ok and unknown == []


def test_numbers_and_percent_before_clause_splitting() -> None:
    raw = "यह संख्या 1,00,000 और १,००,००० तथा 10,000 है, और 12.5% या ५६७८९ भी।"
    expanded = expand_numbers_and_symbols(raw)
    assert "एक लाख" in expanded
    assert "दस हज" in expanded
    assert "दशमलव पांच" in expanded
    assert "प्रतिशत" in expanded

    clauses = split_into_clauses("यह संख्या 1,00,000 है, और 108 श्लोक हैं।")
    # Comma inside 1,00,000 must NOT split clause; only the real comma after है splits
    assert len(clauses) == 2
    assert clauses[0].text == "यह संख्या एक लाख है"
    assert clauses[1].text == "और एक सौ आठ श्लोक हैं"
    assert clauses[0].pause_after_ms == 140
    assert clauses[1].pause_after_ms == 340
    for c in clauses:
        ok, unknown = validate_vocab_coverage(c.text)
        assert ok and unknown == []


def test_number_whitespace_ungrouped_and_negatives() -> None:
    assert normalize_devanagari_text("108 श्लोक") == "एक सौ आठ श्लोक"
    assert normalize_devanagari_text("2 मिनट") == "दो मिनट"
    assert normalize_devanagari_text("2026") == "दो हज\u093cार छब्बीस"
    assert normalize_devanagari_text("10000") == "दस हज\u093cार"
    assert normalize_devanagari_text("५६७८९") == "छप्पन हज\u093cार सात सौ नवासी"
    assert normalize_devanagari_text("RTX 3050") == "रतक्स तीन हज\u093cार पचास"
    assert normalize_devanagari_text("-42 डिग्री") == "माइनस बयालीस डिग्री"
    assert normalize_devanagari_text("-3.14") == "माइनस तीन दशमलव एक चार"
    assert normalize_devanagari_text("10-20 दिन") == "दस-बीस दिन"
    for sample in ("2026", "10000", "५६७८९", "RTX 3050", "-42 डिग्री", "10-20 दिन"):
        ok, unknown = validate_vocab_coverage(normalize_devanagari_text(sample))
        assert ok and unknown == []


def test_latin_code_switch_modes() -> None:
    norm = normalize_devanagari_text("YouTube Shorts पर AI से आवाज़ बनाएं।")
    assert "यूट्यूब" in norm
    assert "शॉर्ट्स" in norm
    assert "ए आई" in norm
    ok, unknown = validate_vocab_coverage(norm)
    assert ok and unknown == []

    stripped = normalize_devanagari_text("नमस्ते Hello दुनिया", on_unknown_latin="strip")
    assert stripped == "नमस्ते दुनिया"

    with pytest.raises(ValueError):
        normalize_devanagari_text("नमस्ते Hello", on_unknown_latin="raise")


def test_custom_lexicon_and_word_boundary(tmp_path: Path) -> None:
    lex_file = tmp_path / "lexicon.json"
    lex_file.write_text(json.dumps({"विवेक": "विवेकः", "राम": "रामः"}, ensure_ascii=False), encoding="utf-8")
    norm = normalize_devanagari_text("राम और रामेश तथा विवेक", lexicon_path=lex_file)
    # Word-boundary must replace राम -> रामः without touching रामेश
    assert "रामः" in norm
    assert "रामेश" in norm
    assert "रामःेश" not in norm
    assert "विवेकः" in norm
    ok, unknown = validate_vocab_coverage(norm)
    assert ok and unknown == []

    # Single-pass lexicon must not double-expand self-referential / multi-word entries
    self_ref = normalize_devanagari_text(
        "राम और ॐ",
        lexicon={"राम": "श्री राम", "ॐ": "ओम् नमः"},
    )
    assert self_ref == "श्री राम और ओम् नमः"
    assert validate_vocab_coverage(self_ref) == (True, [])


def test_clause_splitting_pauses_and_soft_wrap() -> None:
    text = (
        "\ufeff“नमस्ते!” ये पहला वाक्य है, ये दूसरा भाग; तीसरा: चौथा—पांचवां।\n\n"
        "श्लोक समाप्त॥\n"
        + ("धर्मक्षेत्रे " * 30)
    )
    clauses = split_into_clauses(text, max_chars=80)
    assert len(clauses) >= 7
    pauses = [c.pause_after_ms for c in clauses]
    assert 340 in pauses
    assert 140 in pauses
    assert 520 in pauses
    assert 60 in pauses  # soft wrap pause
    for c in clauses:
        assert len(c.text) <= 80
        ok, unknown = validate_vocab_coverage(c.text)
        assert ok, f"Unexpected unknown chars {unknown} in {c.text!r}"


def test_hindi_sanskrit_corpus_zero_unk() -> None:
    samples = [
        "धर्मक्षेत्रे कुरुक्षेत्रे समवेता युयुत्सवः। सत्यमेव जयते नानृतम्।",
        "कर्मण्येवाधिकारस्ते मा फलेषु कदाचन। योगश्चित्तवृत्तिनिरोधः॥",
        "ऋग्वेद के १०८ मंत्रों में से ९५.५% का उच्चारण शुद्ध होना चाहिए।",
        "ज़िंदगी में फ़ैसले और क़दम सोच-समझकर उठाने चाहिए! 🚀✨",
    ]
    for sample in samples:
        norm = normalize_devanagari_text(sample)
        assert len(norm) > 0
        ok, unknown = validate_vocab_coverage(norm)
        assert ok, f"Unknown tokens {unknown} for {sample!r}"
