"""Text normalisation and error rates shared by whisper_check.py and whisper_score.py (standard library only).

Normalisation: stress marks (U+0301) removed, lowercase, hyphens and punctuation to spaces, spaces collapsed. It is language-neutral
(Unicode \\w), so it works for any script; numbers are not expanded (texts.py keeps sentences without digits).
"""
import re


STRESS_MARKS = str.maketrans("", "", "\u0301")   # a stress mark (а́) is not spelling: Whisper never writes it


def normalize(text):
    text = text.translate(STRESS_MARKS)
    text = re.sub(r"[^\w\s]", " ", text.lower().replace("-", " "))
    return re.sub(r"\s+", " ", text).strip()


def edits(ref, hyp):
    """Levenshtein distance between two sequences (characters of a string, or a list of words)."""
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        cur = [i]
        for j, h in enumerate(hyp, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r != h)))
        prev = cur
    return prev[-1]


def cer(ref, hyp):
    return edits(ref, hyp) / max(len(ref), 1)


def wer(ref, hyp):
    return edits(ref.split(), hyp.split()) / max(len(ref.split()), 1)


def corpus_rates(pairs):
    """Corpus CER and WER over (reference, hypothesis) pairs: total edits / total reference length."""
    char_edits = sum(edits(r, h) for r, h in pairs)
    word_edits = sum(edits(r.split(), h.split()) for r, h in pairs)
    return (char_edits / max(sum(len(r) for r, _ in pairs), 1),
            word_edits / max(sum(len(r.split()) for r, _ in pairs), 1))
