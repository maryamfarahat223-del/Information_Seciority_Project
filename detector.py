"""PhishGuard detection logic: rules (English + Arabic) + ML models for text and URLs."""
import re
from pathlib import Path

import joblib

from obfuscation import detect_caesar_obfuscation
from text_utils import normalize_text
from url_features import (BRANDS, SENSITIVE_WORDS, SHORTENERS, SUSPICIOUS_TLDS, brand_lookalike, normalize_url, sender_checks,
                          tld_of, url_feature_vector)
from urllib.parse import urlparse

BASE_DIR = Path(__file__).resolve().parent
TEXT_MODEL_PATH = BASE_DIR / 'model' / 'phishing_text_model.joblib'
URL_MODEL_PATH = BASE_DIR / 'model' / 'url_model.joblib'

# ---------------------------------------------------------------- rule vocabularies
URGENT_TERMS = [
    'urgent', 'immediately', 'act now', 'verify now', 'suspended', 'suspend', 'immediate', 'right away', 'asap', 'at once',
    'expire', 'expired', 'expires today', 'limited time', 'within 24 hours', 'within 12 hours', 'final warning', 'last warning', 'final notice',
    'تأكيد فوري', 'بشكل عاجل', 'عاجل', 'فورا', 'فوراً', 'حالا', 'الآن', 'خلال 24 ساعة', 'خلال 12 ساعة', 'خلال ساعتين', 'سيتم إيقاف', 'تم تعليق',
    'آخر تحذير', 'لفترة محدودة', 'قبل انتهاء', 'انتهت صلاحية', 'انتهت صلاحيتها',
]
CREDENTIAL_TERMS = [
    'password', 'passcode', 'pin code', 'login', 'log in', 'sign in', 'verify your account', 'confirm your identity',
    'account details', 'verify your password', 'confirm your password', 'credentials', 'bank details', 'credit card', 'card number',
    'cvv', 'otp', 'verification code', 'social security',
    'كلمة المرور', 'كلمة السر', 'الرقم السري', 'بياناتك', 'بيانات الحساب', 'بيانات الدخول', 'بيانات بطاقتك', 'رقم البطاقة',
    'رمز التحقق', 'رمز otp', 'بيانات بنكيه', 'بياناتك البنكية', 'بطاقتك الائتمانية', 'صورة بطاقتك', 'سجل الدخول', 'سجل دخولك', 'تسجيل الدخول',
]
THREAT_TERMS = [
    'account has been suspended', 'account is suspended', 'account suspended', 'account has been locked', 'account will be locked',
    'account will be closed', 'account has been blocked', 'account is restricted', 'account has been disabled', 'bank account',
    'unusual activity', 'suspicious activity', 'unauthorized login', 'unauthorized transaction', 'security alert', 'account will be deactivated',
    'حسابك البنكي', 'تم تعليق حسابك', 'تم إيقاف حسابك', 'سيتم إيقاف حسابك', 'سيتم إغلاق حسابك', 'سيتم تعطيل', 'سيتم حظر حسابك', 'تم تجميد',
    'نشاط مشبوه', 'تسجيل دخول مشبوه', 'غير مصرح', 'معرض للخطر', 'تنبيه أمني', 'تم اكتشاف فيروس', 'تم إيقاف حسابك',
]
LINK_PATTERNS = [
    r'\b(?:click|tap|open)\s+(?:here|the link|this link|below)\b',
    r'\b(?:using|via|through|at|use|follow)\s+(?:this|the|following)\s+link\b',
    r'\b(?:this|the|following|below)\s+link\b',
    r'https?://', r'\bwww\.', r'اضغط', r'انقر', r'الرابط', r'رابط', r'عبر هذا',
]
MONEY_TERMS = [
    'payment', 'refund', 'invoice', 'transfer', 'gift card', 'prize', 'claim', 'wallet', 'payment failed', 'you won', 'winner', 'lottery', 'cash',
    'free', 'loan', 'bitcoin', 'crypto',
    'دفع', 'ادفع', 'تحويل', 'جائزه', 'جائزة', 'ربحت', 'مبروك', 'قرض', 'مجانا', 'مجاناً', 'بطاقات هدايا', 'مسترد', 'محفظه', 'رسوم',
]
IMPERSONATION_TERMS = [
    'customer service', 'technical support', 'tech support', 'microsoft support', 'bank security', 'it department',
    'الدعم الفني', 'خدمة العملاء', 'قسم الامن', 'بنكك', 'من البنك',
]
SECRECY_TERMS = ['do not tell', 'keep this confidential', "don't call", 'لا تتصل', 'لا تخبر', 'سرا', 'سراً']
# A message that explicitly warns users not to share secrets is common and legitimate.
SAFE_WARNING_TERMS = ['never ask for your password', 'will never ask', 'do not share your password', 'لن يطلب منك', 'لا تشارك', 'فلا تشاركها', 'لا يلزم اي اجراء', 'لا يلزم أي إجراء']

_NORM_CACHE = {}


def _norm_terms(terms):
    key = id(terms)
    if key not in _NORM_CACHE:
        _NORM_CACHE[key] = [(t, normalize_text(t)) for t in terms]
    return _NORM_CACHE[key]


def term_in(norm_term, text):
    if re.search(r'[\u0600-\u06FF]', norm_term):
        return norm_term in text
    return re.search(r'(?<![a-z0-9])' + re.escape(norm_term) + r'(?![a-z0-9])', text) is not None


def first_match(terms, ntext):
    for original, nt in _norm_terms(terms):
        if term_in(nt, ntext):
            return original
    return None


# ---------------------------------------------------------------- models
def load_text_model():
    try:
        m = joblib.load(TEXT_MODEL_PATH)
        m.predict_proba(['test'])
        return m
    except Exception as exc:
        print(f'[PhishGuard] Saved text model unusable ({exc!r}); retraining.')
    try:
        from training import train_and_evaluate
        m = train_and_evaluate(verbose=False)['text_model']
        return m
    except Exception as exc:
        print(f'[PhishGuard] Could not train text model ({exc!r}); running rules-only.')
        return None


def load_url_model():
    try:
        m = joblib.load(URL_MODEL_PATH)
        m.predict_proba([[0] * 22])
        return m
    except Exception as exc:
        print(f'[PhishGuard] Saved URL model unusable ({exc!r}); retraining.')
    try:
        from training import train_and_evaluate
        return train_and_evaluate(verbose=False)['url_model']
    except Exception as exc:
        print(f'[PhishGuard] Could not train URL model ({exc!r}); URL rules only.')
        return None


text_model = None
url_model = None


def init_models():
    global text_model, url_model
    text_model = load_text_model()
    url_model = load_url_model()


# ---------------------------------------------------------------- URL analysis
def url_rule_score(raw):
    """Rules only. Returns (score, flags, host)."""
    normalized = normalize_url(raw)
    parsed = urlparse(normalized)
    host = (parsed.hostname or '').lower().strip('.')
    flags, score = [], 0
    if not host:
        return 35, ['The URL could not be parsed into a hostname.'], host
    path = parsed.path.lower()
    if parsed.scheme != 'https':
        flags.append('The link does not use HTTPS.'); score += 12
    if re.match(r'^\d{1,3}(?:\.\d{1,3}){3}$', host):
        flags.append('The hostname is an IP address instead of a domain name.'); score += 25
    if len(host) > 45:
        flags.append('The hostname is unusually long.'); score += 10
    if host.count('.') >= 4:
        flags.append('The hostname contains many subdomains.'); score += 10
    if '-' in host:
        flags.append('The hostname contains hyphens, which can be used in lookalike domains.'); score += 8
    if any(ch.isdigit() for ch in host):
        flags.append('The hostname contains numbers.'); score += 5
    if 'xn--' in host:
        flags.append('The domain uses punycode encoding, which can hide lookalike characters.'); score += 25
    if parsed.username or parsed.password or '@' in parsed.netloc:
        flags.append('The URL includes user-info before the hostname, a possible deception technique.'); score += 25
    if tld_of(host) in SUSPICIOUS_TLDS:
        flags.append(f'The domain ends in .{tld_of(host)}, a TLD frequently used in abuse.'); score += 12
    bl = brand_lookalike(host)
    if bl:
        if bl[1] == 'lookalike':
            flags.append(f'The domain looks like a spoof of "{bl[0]}" (character swaps).'); score += 35
        else:
            flags.append(f'The domain contains "{bl[0]}" but is not an official {bl[0]} domain.'); score += 30
    found = [w for w in SENSITIVE_WORDS if w in (host + path)]
    if found:
        flags.append('The URL includes sensitive-action terms: ' + ', '.join(found) + '.'); score += min(15, 5 * len(found))
    if len(parsed.query) > 90:
        flags.append('The URL has a long query string.'); score += 8
    if host in SHORTENERS:
        flags.append('This is a URL-shortening service, so the final destination is obscured.'); score += 20
    try:
        if parsed.port not in (None, 80, 443):
            flags.append(f'The URL uses an unusual port ({parsed.port}).'); score += 10
    except ValueError:
        pass
    return min(100, score), flags, host


def url_ml_probability(raw):
    if url_model is None:
        return None
    try:
        return float(url_model.predict_proba([url_feature_vector(raw)])[0][list(url_model.classes_).index('phishing')])
    except Exception:
        return None


def analyze_url(raw):
    raw = (raw or '').strip()
    if not raw:
        return {'score': 0, 'flags': [], 'normalized': '', 'host': '', 'details': [], 'rule_score': 0, 'ml_score': None}
    rule, flags, host = url_rule_score(raw)
    p = url_ml_probability(raw)
    ml = round(p * 100) if p is not None else None
    score = rule if ml is None else max(rule, round(rule * 0.5 + ml * 0.5))
    if ml is not None and ml >= 85:
        score = max(score, 65)
        flags = flags + ['The URL model rates this address as very similar to known phishing URLs.']
    return {'score': min(100, score), 'flags': flags, 'normalized': normalize_url(raw), 'host': host,
            'details': ['URL checks are performed locally. The site is not opened and its destination is not fetched.'],
            'rule_score': rule, 'ml_score': ml}


# ---------------------------------------------------------------- message analysis
def ml_prediction(text):
    if text_model is None or not (text or '').strip():
        return None
    try:
        hidden = detect_caesar_obfuscation(text)
        if hidden:
            text = text + ' ' + hidden['decoded']
        probs = text_model.predict_proba([normalize_text(text)])[0]
        return float(probs[list(text_model.classes_).index('phishing')])
    except Exception:
        return None


def rule_analysis(text, sender='', url=''):
    """Rules only. Returns (score, flags, url_report)."""
    text = (text or '').strip()
    ntext = normalize_text(' '.join([text, sender or '', url or '']))
    flags, rule_score = [], 0
    urgent = first_match(URGENT_TERMS, ntext)
    credential = first_match(CREDENTIAL_TERMS, ntext)
    threat = first_match(THREAT_TERMS, ntext)
    money = first_match(MONEY_TERMS, ntext)
    imperson = first_match(IMPERSONATION_TERMS, ntext)
    secrecy = first_match(SECRECY_TERMS, ntext)
    safe_warning = first_match(SAFE_WARNING_TERMS, ntext)
    link_hit = any(re.search(p, ntext) for p in LINK_PATTERNS) or bool(url)

    if urgent:
        flags.append(f'Urgency or pressure language detected ({urgent}).'); rule_score += 15
    if threat:
        flags.append(f'Account threat / security-alert language detected ({threat}).'); rule_score += 15
    if credential:
        flags.append(f'The message appears to request sensitive information ({credential}).'); rule_score += 22
    if money:
        flags.append(f'Payment, prize, or money-related language detected ({money}).'); rule_score += 8
    if imperson:
        flags.append(f'Possible impersonation of support/service staff ({imperson}).'); rule_score += 6
    if secrecy:
        flags.append(f'Secrecy wording detected ({secrecy}).'); rule_score += 10
    if link_hit:
        flags.append('The message pushes you to follow a link.'); rule_score += 10
    if credential and (urgent or threat):
        flags.append('Combination: a request for credentials together with pressure/threat wording is a classic phishing pattern.'); rule_score += 20
    if credential and link_hit:
        flags.append('Combination: a request for credentials together with a link to follow.'); rule_score += 10
    if money and urgent and link_hit:
        flags.append('Combination: money wording + urgency + link.'); rule_score += 8
    if safe_warning and rule_score:
        flags.append('The message contains an anti-phishing warning (e.g. "we never ask for your password"), which lowers the risk.')
        rule_score = max(0, rule_score - 25)

    hidden = detect_caesar_obfuscation(text)
    if hidden:
        label = 'ROT13' if hidden['shift'] == 13 else f"Caesar shift {hidden['shift']}"
        flags.append(f"Hidden text: decoding the message with {label} reveals phishing wording ({', '.join(hidden['matches'])}), "
                     'which suggests the text was deliberately obfuscated.')
        rule_score += 30

    for flag, pts in sender_checks(sender, text):
        flags.append('Sender: ' + flag); rule_score += pts

    link_to_check = url or (re.findall(r'https?://[^\s<>"\']+', text) or [''])[0]
    url_report = analyze_url(link_to_check) if link_to_check else None
    if url_report and url_report['flags']:
        flags.extend(['URL: ' + f for f in url_report['flags']])
        rule_score += min(45, url_report['rule_score'])
    return min(100, rule_score), flags, url_report


def level_for(score):
    if score >= 65:
        return 'High', 'Likely phishing'
    if score >= 35:
        return 'Medium', 'Suspicious — verify first'
    return 'Low', 'No strong indicators found'


def analyze_message(text, sender='', url=''):
    rule_score, flags, url_report = rule_analysis(text, sender, url)
    ml_probability = ml_prediction(text)
    ml_score = round(ml_probability * 100) if ml_probability is not None else None
    if ml_score is not None:
        # Strong rule evidence is never diluted by the ML model; a confident ML score can lift a message by itself.
        score = max(rule_score, round(rule_score * 0.5 + ml_score * 0.5))
        if ml_probability >= 0.85:
            score = max(score, 65)
        elif ml_probability >= 0.60:
            score = max(score, 40)
    else:
        score = rule_score
        flags.append('Text model unavailable: score is based on rules only.')
    score = min(100, score)
    if not any(not f.startswith('Text model') for f in flags):
        if ml_probability is not None and ml_probability >= 0.60:
            flags.insert(0, 'The text classifier found patterns similar to phishing/spam examples in its training set.')
        else:
            flags.insert(0, 'No strong phishing indicators were detected by the current checks. This does not guarantee the message is safe.')
    level, verdict = level_for(score)
    return {'score': score, 'level': level, 'verdict': verdict, 'flags': flags, 'recommendations': recommendations_for(level, flags),
            'ml_score': ml_score, 'rule_score': rule_score, 'url_report': url_report}


def recommendations_for(level, flags):
    recs = [
        'Do not use links or phone numbers supplied in the suspicious message.',
        'Verify the claim through the organization’s official app, website typed manually, or a known contact channel.',
    ]
    if level == 'High':
        recs.insert(0, 'Avoid interacting with this message. Do not open attachments or enter credentials.')
    elif level == 'Medium':
        recs.insert(0, 'Pause before interacting. Treat the message as untrusted until independently verified.')
    else:
        recs.insert(0, 'Still be cautious: a low score is not proof that the message is legitimate.')
    return recs
