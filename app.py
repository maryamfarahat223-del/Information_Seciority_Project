from flask import Flask, render_template, request, jsonify
from email import policy
from email.parser import BytesParser
import re
from pathlib import Path

import crypto_vault
import detector

BASE_DIR = Path(__file__).resolve().parent
app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 2 * 1024 * 1024  # 2 MB upload limit

detector.init_models()
analyze_url = detector.analyze_url
analyze_message = detector.analyze_message
recommendations_for = detector.recommendations_for


@app.route('/')
def home():
    return render_template('index.html')


@app.route('/api/scan', methods=['POST'])
def scan():
    data = request.get_json(silent=True) or {}
    kind = data.get('kind', 'email')
    if kind == 'url':
        url_report = analyze_url(data.get('url', ''))
        score = url_report['score']
        level = detector.level_for(score)[0]
        verdict = 'Likely unsafe URL' if level == 'High' else 'Suspicious URL' if level == 'Medium' else 'No strong URL indicators'
        return jsonify({'kind': 'url', 'score': score, 'level': level, 'verdict': verdict,
                       'flags': url_report['flags'] or ['No strong URL indicators found by local checks.'],
                       'recommendations': recommendations_for(level, url_report['flags']),
                       'url_report': url_report})
    result = analyze_message(data.get('message', ''), data.get('sender', ''), data.get('url', ''))
    result['kind'] = 'email'
    return jsonify(result)


@app.route('/api/parse-eml', methods=['POST'])
def parse_eml():
    uploaded = request.files.get('file')
    if not uploaded or not uploaded.filename.lower().endswith('.eml'):
        return jsonify({'error': 'Please upload an .eml file.'}), 400
    try:
        msg = BytesParser(policy=policy.default).parsebytes(uploaded.read())
        subject = msg.get('subject', '')
        sender = msg.get('from', '')
        body = ''
        if msg.is_multipart():
            for part in msg.walk():
                if part.get_content_type() == 'text/plain' and not part.get_filename():
                    try:
                        body += part.get_content() + '\n'
                    except Exception:
                        pass
        else:
            try:
                body = msg.get_content()
            except Exception:
                body = ''
        urls = re.findall(r'https?://[^\s<>"\']+', body)
        return jsonify({'subject': subject, 'sender': sender, 'message': body.strip(), 'urls': urls})
    except Exception:
        return jsonify({'error': 'Could not parse this email file. Please try another .eml file.'}), 400


@app.route('/api/vault/encrypt', methods=['POST'])
def vault_encrypt():
    data = request.get_json(silent=True) or {}
    report = data.get('report')
    text = crypto_vault.build_report(report) if isinstance(report, dict) else data.get('text', '')
    if not text or len(text) > 200_000:
        return jsonify({'error': 'Nothing to encrypt (or the text is too long).'}), 400
    try:
        token, steps = crypto_vault.encrypt_with_steps(text, data.get('passphrase', ''))
        return jsonify({'token': token, 'algorithm': 'DES-CBC', 'steps': steps})
    except crypto_vault.VaultError as exc:
        return jsonify({'error': str(exc)}), 400


@app.route('/api/vault/decrypt', methods=['POST'])
def vault_decrypt():
    data = request.get_json(silent=True) or {}
    try:
        text, steps = crypto_vault.decrypt_with_steps(data.get('token', ''), data.get('passphrase', ''))
        return jsonify({'text': text, 'steps': steps})
    except crypto_vault.VaultError as exc:
        return jsonify({'error': str(exc), 'steps': exc.steps}), 400


@app.route('/api/response-guide', methods=['POST'])
def response_guide():
    data = request.get_json(silent=True) or {}
    situation = data.get('situation', '')
    guides = {
        'clicked': ['Close the suspicious page. Do not download or run anything from it.', 'If a file downloaded, do not open it; scan it with your security software.', 'If the device shows unusual behavior, disconnect it from sensitive accounts and seek trusted IT help.'],
        'password': ['Change the exposed password immediately using the official site or app—not the message link.', 'Sign out other sessions and enable multi-factor authentication.', 'Change the same password anywhere else you reused it.'],
        'bank': ['Contact your bank using the number on your card or official app.', 'Ask the bank to secure or freeze affected payment access if needed.', 'Monitor transactions and report unauthorized activity immediately.'],
        'file': ['Do not open the downloaded attachment.', 'Delete it only if safe to do so, or isolate it and use trusted security software to scan.', 'If it was executed, contact trusted IT/security support and check for suspicious activity.'],
        'none': ['Do not interact with the message or link.', 'Report it through your email provider or organization’s official reporting channel.', 'Delete or quarantine it after reporting, according to your organization’s process.']
    }
    return jsonify({'title': 'Recommended response', 'steps': guides.get(situation, guides['none'])})


if __name__ == '__main__':
    app.run(debug=False, host='127.0.0.1', port=5000)
