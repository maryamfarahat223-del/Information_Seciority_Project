"""Text normalisation shared by the rules and the ML model (Arabic + English)."""
import re

_DIACRITICS = re.compile(r'[\u064B-\u065F\u0670\u0640]')  # tashkeel + tatweel
_AR_DIGITS = str.maketrans('٠١٢٣٤٥٦٧٨٩', '0123456789')


def normalize_text(text):
    """Lowercase, remove Arabic diacritics/tatweel, unify alef/ya/ta-marbuta forms, Arabic digits -> 0-9."""
    t = (text or '').lower().translate(_AR_DIGITS)
    t = _DIACRITICS.sub('', t)
    t = re.sub('[إأآٱ]', 'ا', t)
    t = t.replace('ى', 'ي').replace('ة', 'ه').replace('ؤ', 'و').replace('ئ', 'ي')
    return re.sub(r'\s+', ' ', t).strip()
