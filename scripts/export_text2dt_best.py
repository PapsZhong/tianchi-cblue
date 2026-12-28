"""Public fallback for aligning a tree mention to a nearby source substring."""
from difflib import SequenceMatcher


def snap(mention, text, min_ratio=0.80):
    """Prefer an exact match, then the closest equal-length span above threshold."""
    if not mention or not text:
        return None
    if mention in text:
        return mention
    width = len(mention)
    best, score = None, (0.0, 0)
    matcher = SequenceMatcher(None, "", mention, autojunk=False)
    for start in range(len(text) - width + 1):
        span = text[start:start + width]
        matcher.set_seq1(span)
        if matcher.quick_ratio() < max(min_ratio, score[0]):
            continue
        ratio = matcher.ratio()
        # Break ties by preferring substitutions over a shifted alignment.
        quality = ratio, sum(a == b for a, b in zip(span, mention))
        if ratio >= min_ratio and quality > score:
            best, score = span, quality
    return best
