"""URL and sender feature extraction (strings only, nothing is ever fetched)."""
import math
import re
from urllib.parse import urlparse

SHORTENERS = {'bit.ly', 'tinyurl.com', 't.co', 'goo.gl', 'is.gd', 'ow.ly', 'cutt.ly', 'rebrand.ly', 'shorturl.at', 'tiny.cc', 'buff.ly'}
SUSPICIOUS_TLDS = {'zip', 'mov', 'top', 'xyz', 'tk', 'ml', 'ga', 'cf', 'gq', 'click', 'link', 'buzz', 'work', 'rest', 'country',
                   'icu', 'cyou', 'online', 'site', 'store', 'shop', 'live', 'support', 'monster', 'cam', 'sbs', 'cfd'}
SENSITIVE_WORDS = ['login', 'verify', 'secure', 'account', 'update', 'password', 'bank', 'signin', 'confirm', 'wallet', 'billing', 'webscr', 'auth']
# brand -> official registrable domains
BRANDS = {
    'paypal': ['paypal.com'], 'apple': ['apple.com', 'icloud.com'], 'microsoft': ['microsoft.com', 'live.com', 'office.com', 'outlook.com'],
    'google': ['google.com', 'gmail.com', 'youtube.com'], 'amazon': ['amazon.com', 'amazon.eg', 'amazon.sa', 'amazon.ae'],
    'facebook': ['facebook.com', 'fb.com'], 'instagram': ['instagram.com'], 'netflix': ['netflix.com'], 'whatsapp': ['whatsapp.com'],
    'dhl': ['dhl.com'], 'fedex': ['fedex.com'], 'hsbc': ['hsbc.com', 'hsbc.com.eg'], 'cib': ['cibeg.com'], 'banquemisr': ['banquemisr.com'],
    'vodafone': ['vodafone.com', 'vodafone.com.eg'], 'etisalat': ['etisalat.eg', 'etisalat.com'], 'instapay': ['instapay.eg'],
    'binance': ['binance.com'], 'dropbox': ['dropbox.com'], 'linkedin': ['linkedin.com'], 'steam': ['steampowered.com', 'steamcommunity.com'],
}
_LEET = str.maketrans({'0': 'o', '1': 'l', '3': 'e', '5': 's', '$': 's', '4': 'a', '7': 't'})
_TWO_PART = {'co.uk', 'com.eg', 'com.au', 'com.br', 'co.in', 'com.sa', 'org.uk', 'gov.eg', 'edu.eg', 'com.tr', 'co.za'}


def registrable_domain(host):
    parts = host.split('.')
    if len(parts) >= 3 and '.'.join(parts[-2:]) in _TWO_PART:
        return '.'.join(parts[-3:])
    return '.'.join(parts[-2:]) if len(parts) >= 2 else host


def tld_of(host):
    return host.rsplit('.', 1)[-1] if '.' in host else ''


def is_official(host, brand):
    reg = registrable_domain(host)
    return reg in BRANDS[brand]


def brand_lookalike(host):
    """Return (brand, kind) if the host imitates a known brand but is not an official domain.
    kind: 'lookalike' (paypa1, rn for m...) or 'brand-in-domain' (paypal-secure.com, paypal.evil.com)."""
    host = host.lower()
    reg = registrable_domain(host)
    for brand, official in BRANDS.items():
        if reg in official:
            continue
        label = reg.split('.')[0]
        collapsed = label.replace('rn', 'm').translate(_LEET)
        if brand in collapsed.replace('-', '') and brand not in label.replace('-', ''):
            return brand, 'lookalike'
        if brand in host.replace('-', ''):
            return brand, 'brand-in-domain'
    return None


def entropy(s):
    if not s:
        return 0.0
    freq = {c: s.count(c) for c in set(s)}
    return -sum(v / len(s) * math.log2(v / len(s)) for v in freq.values())


def normalize_url(raw):
    raw = (raw or '').strip()
    if not raw:
        return ''
    if not re.match(r'^[a-zA-Z][a-zA-Z0-9+.-]*://', raw):
        raw = 'http://' + raw
    return raw


FEATURE_NAMES = ['url_len', 'host_len', 'n_dots', 'n_subdomains', 'host_hyphens', 'host_digit_ratio', 'path_len', 'path_depth', 'query_len',
                 'has_at', 'is_ip', 'is_https', 'punycode', 'bad_tld', 'shortener', 'sensitive_words', 'brand_trick', 'host_entropy',
                 'has_port', 'double_slash_path', 'special_chars', 'userinfo']


def url_feature_vector(raw):
    u = normalize_url(raw)
    p = urlparse(u)
    host = (p.hostname or '').lower().strip('.')
    path = p.path or ''
    sens = sum(1 for w in SENSITIVE_WORDS if w in (host + path.lower()))
    try:
        port = p.port
    except ValueError:
        port = None
    vec = [len(u), len(host), host.count('.'), max(0, host.count('.') - 1), host.count('-'),
           sum(c.isdigit() for c in host) / max(1, len(host)), len(path), path.count('/'), len(p.query),
           int('@' in u), int(bool(re.match(r'^\d{1,3}(?:\.\d{1,3}){3}$', host))), int(p.scheme == 'https'), int('xn--' in host),
           int(tld_of(host) in SUSPICIOUS_TLDS), int(host in SHORTENERS), sens, int(brand_lookalike(host) is not None),
           entropy(host), int(port not in (None, 80, 443)), int('//' in path), sum(path.count(c) for c in '%=&~_'), int(bool(p.username or p.password))]
    return vec


def sender_checks(sender, context_text=''):
    """Return list of (flag, points) for the From field. sender may be 'Name <a@b.com>'."""
    out = []
    if not sender:
        return out
    s = sender.strip()
    m = re.search(r'<([^<>@\s]+@[^<>\s]+)>', s) or re.search(r'([^\s<>@]+@[^\s<>]+)', s)
    addr = m.group(1).lower() if m else ''
    display = s.replace(m.group(0), '').strip(' "\'') .lower() if m else s.lower()
    domain = addr.split('@')[-1] if addr else ''
    if not addr:
        out.append(('The sender field does not look like an email address.', 5))
        return out
    free = domain in {'gmail.com', 'outlook.com', 'yahoo.com', 'hotmail.com', 'aol.com', 'proton.me', 'mail.com', 'yahoo.net', 'outlook.net'}
    ctx = (context_text or '').lower() + ' ' + display
    if free and any(x in ctx for x in ['bank', 'university', 'government', 'microsoft', 'apple', 'paypal', 'support', 'security team', 'بنك', 'جامعه', 'جامعة', 'الدعم']):
        out.append(('The sender uses a free email provider while claiming to represent an organization.', 18))
    for brand, official in BRANDS.items():
        if brand in display.replace(' ', '') and registrable_domain(domain) not in official:
            out.append((f'Display name mentions "{brand}" but the sending domain ({domain}) is not an official {brand} domain.', 25))
            break
    bl = brand_lookalike(domain)
    if bl:
        out.append((f'The sender domain imitates "{bl[0]}" ({domain}).', 25))
    if tld_of(domain) in SUSPICIOUS_TLDS:
        out.append((f'The sender domain uses a TLD often seen in abuse (.{tld_of(domain)}).', 8))
    if re.search(r'\d{4,}', domain.split('.')[0]):
        out.append(('The sender domain contains a long run of digits.', 6))
    return out
