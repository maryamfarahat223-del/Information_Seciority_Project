"""Hidden-text detection: tries every Caesar shift (1-25, which includes ROT13) on a message.

A Caesar cipher has only 26 keys, so brute force is trivial. If one shift turns the text into
wording that matches the phishing vocabulary (credentials / urgency / threats) while the text as
written contains none of it, the message is flagged as deliberately obfuscated.
"""
import re

from text_utils import normalize_text

_NEEDS = None


def _vocabulary():
    """English phishing terms (letters only, 6+ characters) from the detector's own lists."""
    global _NEEDS
    if _NEEDS is None:
        import detector  # local import avoids a circular import at load time
        terms = detector.URGENT_TERMS + detector.CREDENTIAL_TERMS + detector.THREAT_TERMS
        _NEEDS = sorted({t.lower() for t in terms if re.fullmatch(r"[a-z ]{6,}", t.lower())})
    return _NEEDS


def caesar_shift(text, shift):
    """Shift every Latin letter by `shift` positions (keeps case, leaves other characters)."""
    out = []
    for ch in text:
        if 'a' <= ch <= 'z':
            out.append(chr((ord(ch) - 97 + shift) % 26 + 97))
        elif 'A' <= ch <= 'Z':
            out.append(chr((ord(ch) - 65 + shift) % 26 + 65))
        else:
            out.append(ch)
    return ''.join(out)


def _matches(text):
    import detector
    nt = normalize_text(text)
    return [t for t in _vocabulary() if detector.term_in(t, nt)]


def detect_caesar_obfuscation(text):
    """Return {'shift', 'decoded', 'matches'} when a Caesar shift reveals phishing wording, else None."""
    text = (text or '').strip()
    if len(text) < 6 or not re.search(r'[A-Za-z]{4,}', text):
        return None
    plain_hits = len(_matches(text))
    best = None
    for k in range(1, 26):
        decoded = caesar_shift(text, -k)
        hits = _matches(decoded)
        if best is None or len(hits) > len(best[2]):
            best = (k, decoded, hits)
    k, decoded, hits = best
    long_hit = any(len(h) >= 8 for h in hits)
    if hits and (len(hits) >= plain_hits + 2 or (plain_hits == 0 and long_hit)):
        return {'shift': k, 'decoded': decoded, 'matches': hits[:4]}
    return None
