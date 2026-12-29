# Data sources

| File | Source | License / terms |
|---|---|---|
| data/training_examples.csv | Original classroom examples (77) | the project's own |
| data/arabic_examples.csv | 60 Arabic messages (30 phishing, 30 normal) written for this project (synthetic) | project's own |
| data/text_dataset.csv (spamassassin_*) | Apache SpamAssassin public corpus, 2003-02-28 (spam 496, easy_ham 700, hard_ham 250): https://spamassassin.apache.org/old/publiccorpus/ | public corpus, provided as-is by the Apache SpamAssassin project |
| data/text_dataset.csv (uci_sms_spam) | UCI SMS Spam Collection (747 spam, 800 ham sampled): https://archive.ics.uci.edu/dataset/228/sms+spam+collection | CC BY 4.0 (Almeida & Hidalgo) |
| data/url_dataset.csv (openphish_feed) | OpenPhish community feed, 300 phishing URLs, fetched 2026-11-25: https://github.com/openphish/public_feed | non-commercial use only |
| data/url_dataset.csv (tranco_top_sites) | 600 legit URLs built from the Tranco top-sites list https://tranco-list.eu with common paths added | free for research |

Notes
- "phishing" label for texts means phishing OR spam. The public spam corpora mix both, so the text model is really a "scam/spam-like message" detector.
- Ham/spam emails are from 2003, so modern phishing wording may differ.
- Rebuild with `python scripts/build_datasets.py --raw RAW_DIR` (not needed to run the app).
