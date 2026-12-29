"""Encrypted report vault: DES in CBC mode.

Scan reports can contain sensitive email text, so they can be saved encrypted with a passphrase.

Token layout (Base64 text, prefixed "PGV1:"):  salt (16 bytes) | IV (8 bytes) | DES-CBC ciphertext
The 8-byte DES key is derived from the passphrase with PBKDF2-HMAC-SHA256 and the random salt.
A fixed marker is placed in front of the plaintext so a wrong passphrase is detected reliably.
"""
import base64
import hashlib
from datetime import datetime

from Crypto.Cipher import DES
from Crypto.Random import get_random_bytes
from Crypto.Util.Padding import pad, unpad

PREFIX = 'PGV1:'
MARKER = b'PHISHGUARD-REPORT\n'
SALT_LEN, IV_LEN = 16, DES.block_size  # DES block size = 8 bytes (64 bits)
PBKDF2_ROUNDS = 100_000
MIN_PASSPHRASE_LEN = 4


class VaultError(ValueError):
    """Raised for bad input, a wrong passphrase, or a damaged token. `steps` holds the trace up to the failure."""

    def __init__(self, message, steps=None):
        super().__init__(message)
        self.steps = steps or []


MAX_SHOWN_BLOCKS = 4  # long reports: only the first blocks are listed in the step-by-step view


def _hx(data):
    return data.hex().upper()


def _txt(data):
    return ''.join(chr(c) if 32 <= c < 127 else '·' for c in data)


def _xor(a, b):
    return bytes(x ^ y for x, y in zip(a, b))


def derive_key(passphrase, salt):
    return hashlib.pbkdf2_hmac('sha256', passphrase.encode('utf-8'), salt, PBKDF2_ROUNDS, dklen=8)


def _check_passphrase(passphrase):
    if not isinstance(passphrase, str) or len(passphrase) < MIN_PASSPHRASE_LEN:
        raise VaultError(f'The passphrase must be at least {MIN_PASSPHRASE_LEN} characters.')


def _step(title, detail, table=None, status='ok', viz=None):
    step = {'title': title, 'detail': detail, 'status': status}
    if table:
        step['table'] = table
    if viz:
        step['viz'] = viz  # data for the visual diagrams drawn by the web page
    return step


def _shown(rows, total):
    note = None
    if total > MAX_SHOWN_BLOCKS:
        note = f'Only the first {MAX_SHOWN_BLOCKS} of {total} blocks are shown. Every remaining block goes through exactly the same process.'
    return rows[:MAX_SHOWN_BLOCKS], note


def encrypt_with_steps(plaintext, passphrase, salt=None, iv=None):
    """Encrypt with DES-CBC. Returns (token, steps); steps explain every stage.

    CBC is applied block by block here (XOR with the previous ciphertext block, then one DES block
    encryption), which gives exactly the same bytes as the library's DES.MODE_CBC."""
    _check_passphrase(passphrase)
    salt = salt or get_random_bytes(SALT_LEN)
    iv = iv or get_random_bytes(IV_LEN)
    steps = [
        _step('1. Passphrase', f'You typed a passphrase of {len(passphrase)} characters. It is only used to build the key and is never stored or placed in the output.'),
        _step('2. Random salt', f'A random {SALT_LEN}-byte salt is generated: {_hx(salt)}. It makes the same passphrase give a different key every time.'),
    ]
    key = derive_key(passphrase, salt)
    steps.append(_step('3. Key derivation (PBKDF2-HMAC-SHA256)',
                       f'The passphrase and salt are hashed {PBKDF2_ROUNDS:,} times to produce the 8-byte (64-bit) DES key: {_hx(key)}. '
                       'Of those 64 bits, 56 are the real key and 8 are parity bits.',
                       viz={'kind': 'key', 'salt': _hx(salt), 'key': _hx(key), 'rounds': PBKDF2_ROUNDS}))
    data = MARKER + (plaintext or '').encode('utf-8')
    steps.append(_step('4. Prepare the plaintext',
                       f'A fixed marker is added in front of your text so a wrong passphrase can be detected later. The plaintext is converted to {len(data)} bytes (UTF-8).'))
    padded = pad(data, DES.block_size)
    pad_len = len(padded) - len(data)
    blocks = [padded[i:i + DES.block_size] for i in range(0, len(padded), DES.block_size)]
    steps.append(_step('5. Padding (PKCS#7)',
                       f'DES works on 64-bit (8-byte) blocks, so {pad_len} byte(s) of value {pad_len:02X} are added. The message becomes {len(padded)} bytes = {len(blocks)} blocks.',
                       viz={'kind': 'layout', 'total': len(blocks),
                            'blocks': [[{'b': f'{byte:02X}', 'k': 'marker' if j < len(MARKER) else 'pad' if j >= len(data) else 'text'}
                                        for j, byte in enumerate(padded[bi * 8:bi * 8 + 8], start=bi * 8)]
                                       for bi in range(min(len(blocks), MAX_SHOWN_BLOCKS))]}))
    steps.append(_step('6. Random IV', f'A random 8-byte Initialization Vector is generated: {_hx(iv)}. It acts as the "previous ciphertext" for the first block.'))

    ecb, prev, out, rows, vblocks = DES.new(key, DES.MODE_ECB), iv, b'', [], []
    for i, block in enumerate(blocks, 1):
        xored = _xor(block, prev)
        cipher_block = ecb.encrypt(xored)
        rows.append([str(i), _hx(block), _txt(block), _hx(prev), _hx(xored), _hx(cipher_block)])
        vblocks.append({'index': i, 'plain': _hx(block), 'prev': _hx(prev), 'xored': _hx(xored), 'cipher': _hx(cipher_block), 'text': _txt(block)})
        out += cipher_block
        prev = cipher_block
    shown, note = _shown(rows, len(blocks))
    steps.append(_step('7. CBC encryption, block by block',
                       'For each block: (a) XOR the plaintext block with the previous ciphertext block (the IV for block 1), '
                       '(b) encrypt the result with DES using the key. The ciphertext block then feeds the next block, so identical plaintext blocks give different ciphertext.',
                       {'columns': ['Block', 'Plaintext (hex)', 'Text', 'XOR with (prev cipher / IV)', 'After XOR', 'DES output = ciphertext'],
                        'rows': shown, 'note': note},
                       viz={'kind': 'cbc', 'mode': 'encrypt', 'iv': _hx(iv), 'key': _hx(key), 'total': len(blocks), 'blocks': vblocks[:MAX_SHOWN_BLOCKS]}))
    token = PREFIX + base64.b64encode(salt + iv + out).decode('ascii')
    steps.append(_step('8. Package the result',
                       f'salt ({SALT_LEN} bytes) + IV ({IV_LEN} bytes) + ciphertext ({len(out)} bytes) are joined and encoded as Base64 with the prefix "{PREFIX}". '
                       'The salt and IV are not secret; without the passphrase the ciphertext cannot be opened.'))
    return token, steps


def decrypt_with_steps(token, passphrase):
    """Decrypt a token from encrypt_with_steps. Returns (text, steps). Raises VaultError (with the steps so far)."""
    _check_passphrase(passphrase)
    steps = []

    def fail(message, title, detail):
        steps.append(_step(title, detail, status='error'))
        raise VaultError(message, steps)

    token = (token or '').strip()
    if not token.startswith(PREFIX):
        fail('This is not a PhishGuard encrypted report.', '1. Read the token', f'The text does not start with "{PREFIX}", so it is not a PhishGuard encrypted report.')
    try:
        raw = base64.b64decode(token[len(PREFIX):], validate=True)
    except Exception:
        fail('The encrypted report is damaged (invalid Base64).', '1. Read the token', 'The Base64 part could not be decoded, so the text was changed or cut.')
    if len(raw) < SALT_LEN + IV_LEN + DES.block_size or (len(raw) - SALT_LEN - IV_LEN) % DES.block_size:
        fail('The encrypted report is damaged (wrong length).', '1. Read the token', f'After Base64 decoding there are {len(raw)} bytes, which is not salt + IV + whole 8-byte blocks.')
    steps.append(_step('1. Read the token', f'The prefix "{PREFIX}" is recognised and the Base64 text is decoded to {len(raw)} bytes.'))

    salt, iv, ciphertext = raw[:SALT_LEN], raw[SALT_LEN:SALT_LEN + IV_LEN], raw[SALT_LEN + IV_LEN:]
    blocks = [ciphertext[i:i + DES.block_size] for i in range(0, len(ciphertext), DES.block_size)]
    steps.append(_step('2. Split the data',
                       f'Salt = {_hx(salt)}, IV = {_hx(iv)}, ciphertext = {len(ciphertext)} bytes ({len(blocks)} blocks of 8 bytes).'))
    key = derive_key(passphrase, salt)
    steps.append(_step('3. Rebuild the key',
                       f'The passphrase you entered and the stored salt go through PBKDF2 ({PBKDF2_ROUNDS:,} rounds) again, giving the DES key {_hx(key)}. '
                       'The same passphrase and salt always give the same key; a different passphrase gives a different key.',
                       viz={'kind': 'key', 'salt': _hx(salt), 'key': _hx(key), 'rounds': PBKDF2_ROUNDS}))

    ecb, prev, plain, rows, vblocks = DES.new(key, DES.MODE_ECB), iv, b'', [], []
    for i, block in enumerate(blocks, 1):
        decrypted = ecb.decrypt(block)
        plain_block = _xor(decrypted, prev)
        rows.append([str(i), _hx(block), _hx(decrypted), _hx(prev), _hx(plain_block), _txt(plain_block)])
        vblocks.append({'index': i, 'cipher': _hx(block), 'decrypted': _hx(decrypted), 'prev': _hx(prev), 'plain': _hx(plain_block), 'text': _txt(plain_block)})
        plain += plain_block
        prev = block
    shown, note = _shown(rows, len(blocks))
    steps.append(_step('4. CBC decryption, block by block',
                       'For each ciphertext block: (a) decrypt it with DES using the key, (b) XOR the result with the previous ciphertext block (the IV for block 1) to get the plaintext block. '
                       'This is the exact reverse of encryption.',
                       {'columns': ['Block', 'Ciphertext (hex)', 'DES decrypt output', 'XOR with (prev cipher / IV)', 'Plaintext (hex)', 'Text'],
                        'rows': shown, 'note': note},
                       viz={'kind': 'cbc', 'mode': 'decrypt', 'iv': _hx(iv), 'key': _hx(key), 'total': len(blocks), 'blocks': vblocks[:MAX_SHOWN_BLOCKS]}))
    try:
        unpadded = unpad(plain, DES.block_size)
    except ValueError:
        fail('Wrong passphrase or damaged report.', '5. Remove the padding',
             'The last bytes are not valid padding. With a wrong key the decrypted bytes are random, so this check fails. This usually means the passphrase is wrong.')
    steps.append(_step('5. Remove the padding', f'The padding bytes at the end are valid and are removed ({len(plain) - len(unpadded)} byte(s)).'))
    if not unpadded.startswith(MARKER):
        fail('Wrong passphrase or damaged report.', '6. Check the marker',
             'The fixed marker is missing at the start of the decrypted data, so the passphrase is wrong or the report was changed.')
    steps.append(_step('6. Check the marker', 'The fixed marker is found at the start, which confirms the passphrase is correct.'))
    text = unpadded[len(MARKER):].decode('utf-8', errors='replace')
    steps.append(_step('7. Result', f'The marker is removed and the remaining {len(unpadded) - len(MARKER)} bytes are decoded as UTF-8 text.'))
    return text, steps


def encrypt_text(plaintext, passphrase):
    """Encrypt text with DES-CBC and return a Base64 token."""
    return encrypt_with_steps(plaintext, passphrase)[0]


def decrypt_text(token, passphrase):
    """Decrypt a token produced by encrypt_text. Raises VaultError on any failure."""
    return decrypt_with_steps(token, passphrase)[0]


def build_report(result):
    """Turn a /api/scan result dict into a readable plain-text report."""
    lines = ['PhishGuard scan report', f'Created: {datetime.now():%Y-%m-%d %H:%M}', '',
             f"Type: {result.get('kind', 'email')}",
             f"Verdict: {result.get('verdict', '')}",
             f"Risk: {result.get('level', '')} ({result.get('score', 0)}/100)", '']
    url_report = result.get('url_report') or {}
    if url_report.get('normalized'):
        lines += [f"URL analysed: {url_report['normalized']}", '']
    if result.get('flags'):
        lines += ['Warning signs:'] + [f'  - {f}' for f in result['flags']] + ['']
    if result.get('recommendations'):
        lines += ['Recommended actions:'] + [f'  - {r}' for r in result['recommendations']]
    return '\n'.join(lines).strip()
