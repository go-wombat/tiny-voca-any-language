"""Digits to words with num2words, one function shared by every place that reads text.

The teacher reads the spelled-out text, tiny-voca's frontend expands the same digits the same way before
eSpeak (scripts/tv.py), and Whisper's digits are expanded before scoring. So audio, tokens and the check
always agree on how a number is said, in any language num2words supports.

    expand_numbers("Det koster 25,50 kroner i 2024", lang="da", decimal=",")
    -> "Det koster femogtyve komma fem kroner i totusind og fireogtyve"

Handled: integers, numbers with thousands separators (1.000 / 1,000 by `decimal`), decimals. Ordinals,
dates and times are read as their digits; write template frames so that cardinals are what is meant.
"""
import re

_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")


def expand_numbers(text, lang, decimal="."):
    from num2words import num2words
    thousands = "." if decimal == "," else ","

    def spell(match):
        s = match.group(0)
        if re.fullmatch(rf"\d{{1,3}}(?:{re.escape(thousands)}\d{{3}})+", s):
            s = s.replace(thousands, "")
        if decimal in s and re.fullmatch(rf"\d+{re.escape(decimal)}\d+", s):
            return num2words(float(s.replace(decimal, ".")), lang=lang)
        if re.fullmatch(r"\d+", s):
            return num2words(int(s), lang=lang)
        return " ".join(num2words(int(part), lang=lang) for part in re.findall(r"\d+", s))

    return _NUMBER.sub(spell, text)
