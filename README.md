# PhishGuard — Phishing Detection & Protection (classroom prototype)

A lightweight web app for phishing email and URL analysis with a hybrid prototype detector (TF-IDF/Logistic Regression text model + local security rules), risk scoring, explanations, prevention guidance, and an incident response guide.

## Features
- Paste email content, optional sender, and an optional embedded URL.
- Upload a `.eml` email file and extract its subject, sender, body, and first link.
- Scan a URL locally (no visit/fetch of the target).
- Risk score and Low/Medium/High result with explanation flags.
- Practical recommendations and response steps if a user clicked, entered credentials/banking information, or downloaded a file.

- **Encrypted reports (DES-CBC):** after a scan, save the report encrypted with a passphrase (`crypto_vault.py`), then open it later from the "Encrypt and open reports" section. Every encryption and decryption shows a step-by-step explanation (salt, key derivation, padding, IV, and each CBC block with its XOR and DES output). The steps include visual diagrams: key derivation flow, the message split into 8-byte blocks (marker / text / padding), an animated CBC chain diagram, and a bit-by-bit XOR view for each block. There is also a box to encrypt any short text and watch the steps. The DES key is derived from the passphrase (PBKDF2) and each report uses a random salt and IV.
- **Hidden-text detection (Caesar brute force):** `obfuscation.py` tries all 25 Caesar shifts (including ROT13) on a message; if one reveals phishing wording that is not visible in the text as written, the message is flagged and the decoded text is also given to the ML model.

## Run locally
Recommended Python 3.10 or 3.11.

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
# source .venv/bin/activate
pip install -r requirements.txt
python app.py
```
Open `http://127.0.0.1:5000`.

## Retrain / evaluate / test
```bash
python train_model.py      # compares 5 text models + 3 URL models by cross-validation, saves the best
python evaluate.py         # before-vs-after table on held-out data -> results/EVALUATION.md
python -m unittest discover -s tests -v
```
If the saved models can't be loaded (different scikit-learn version) the app retrains automatically at start (takes ~2 minutes).

## Course algorithms used
| Algorithm (lectures 4-5) | Where | Purpose |
|---|---|---|
| DES (block cipher, Feistel, CBC mode) | `crypto_vault.py`, `/api/vault/*` | Confidentiality of saved scan reports |
| Caesar cipher + brute force (26 keys) | `obfuscation.py`, `detector.py` | Detect messages whose phishing wording is hidden by a shift |

## What changed in v2
- Data: ~3,000 labeled messages (SpamAssassin + UCI SMS + Arabic examples) and 900 URLs (OpenPhish + Tranco). Sources: `DATA_SOURCES.md`.
- Evaluation: proper train/test split (the original 77 examples always stay in train), precision / recall / F1 / confusion matrix.
- Models compared: Logistic Regression, Naive Bayes, Linear SVM, Random Forest (text); LogReg, Random Forest, Gradient Boosting (URL). Best by 5-fold CV F1.
- Features: word + character TF-IDF; Arabic normalization; URL lookalike brands (paypa1), suspicious TLDs, entropy, ports, sender-vs-brand mismatch.
- Rules: much larger Arabic vocabulary, impersonation/secrecy cues, "we never ask for your password" warning discount.
- Code split into `detector.py`, `training.py`, `url_features.py`, `text_utils.py`; 17 unit tests.
- The original app is kept in `legacy/` only so `evaluate.py` can reproduce the "before" numbers.

## Important limitations / safety
- This is an educational prototype, not a production security product.
- The model is trained on public spam/phishing corpora (old, 2003) plus a few synthetic Arabic examples. Arabic coverage is small.
- URL checks inspect the URL string only. The app does not open URLs, resolve DNS, or fetch websites, to avoid unsafe link interaction.
- URL rules are indicators, not definitive evidence. HTTPS alone does not make a URL trustworthy.
- Avoid uploading real sensitive email content in demonstrations. The `.eml` endpoint only parses the file locally in this app; uploaded content is not saved to a database.

## Suggested demo inputs
- High-risk email: `Urgent! Your bank account is suspended. Verify your password immediately using this link.`
- Normal email: `Reminder: the team meeting is at 2 PM. Please review the agenda.`
- Risky URL sample: `http://bit.ly/login-confirm`
- URL with suspicious hostname: `http://192.168.2.5/account/verify`

Use example-only messages and domains during the class demo. Do not use real credentials or click test links.
