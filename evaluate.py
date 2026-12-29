"""Before/after comparison on the SAME held-out test sets.   python evaluate.py
BEFORE = the original PhishGuard (legacy/original_app.py: 77-example TF-IDF+LogReg + old rules).
AFTER  = the improved detector. Neither saw the test rows during training."""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import detector
from training import load_text_splits, load_url_splits, metrics
from text_utils import normalize_text

spec = importlib.util.spec_from_file_location('legacy_app', ROOT / 'legacy' / 'original_app.py')
legacy = importlib.util.module_from_spec(spec); spec.loader.exec_module(legacy)
detector.init_models()

_, test = load_text_splits()
_, utest = load_url_splits()
y = test['label'].tolist()
is_ar = test['text'].str.contains(r'[\u0600-\u06FF]').values


def to_label(scores, thr):
    return ['phishing' if s >= thr else 'legit' for s in scores]


def rows(name, scores_fn, thr_list=(35, 65)):
    return None


res = {}
old_scores = [legacy.analyze_message(t)['score'] for t in test['text']]
new_scores = [detector.analyze_message(t)['score'] for t in test['text']]
new_rule = [detector.rule_analysis(t)[0] for t in test['text']]
old_rule = [legacy.analyze_message(t)['rule_score'] for t in test['text']]
old_ml = [(legacy.ml_prediction(t) or 0) * 100 for t in test['text']]
new_ml = [(detector.ml_prediction(t) or 0) * 100 for t in test['text']]
systems = {
    'BEFORE: full app (rules+ML), Medium+ flagged': (old_scores, 35),
    'BEFORE: full app, High only flagged': (old_scores, 65),
    'BEFORE: rules only': (old_rule, 35),
    'BEFORE: ML only (77 examples)': (old_ml, 50),
    'AFTER: full app (rules+ML), Medium+ flagged': (new_scores, 35),
    'AFTER: full app, High only flagged': (new_scores, 65),
    'AFTER: rules only': (new_rule, 35),
    'AFTER: ML only (SVM)': (new_ml, 50),
}
res['text_all'] = {k: metrics(y, to_label(s, t)) for k, (s, t) in systems.items()}
for tag, mask in [('arabic_subset', is_ar), ('english_subset', ~is_ar)]:
    yy = [v for v, m in zip(y, mask) if m]
    res[tag] = {'n': int(mask.sum()), **{k: metrics(yy, to_label([x for x, m in zip(s, mask) if m], t))
                for k, (s, t) in systems.items() if 'Medium+' in k or 'ML only' in k}}
res['text_test_size'] = {'n': len(test), 'phishing': int((test['label'] == 'phishing').sum()), 'legit': int((test['label'] == 'legit').sum())}

uy = utest['label'].tolist()
u_old = [legacy.analyze_url(u)['score'] for u in utest['url']]
u_new = [detector.analyze_url(u)['score'] for u in utest['url']]
u_new_rule = [detector.analyze_url(u)['rule_score'] for u in utest['url']]
res['url'] = {
    'BEFORE: old URL rules, Medium+ flagged': metrics(uy, to_label(u_old, 35)),
    'AFTER: rules only (expanded)': metrics(uy, to_label(u_new_rule, 35)),
    'AFTER: rules + Random-Forest model': metrics(uy, to_label(u_new, 35)),
    'url_test_size': {'n': len(utest), 'phishing': int((utest['label'] == 'phishing').sum())},
}
(ROOT / 'results').mkdir(exist_ok=True)
(ROOT / 'results' / 'evaluation.json').write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding='utf-8')


def table(d):
    s = '| System | Accuracy | Precision | Recall | F1 | TP | FP | FN | TN |\n|---|---|---|---|---|---|---|---|---|\n'
    for k, m in d.items():
        if isinstance(m, dict) and 'f1' in m:
            s += f"| {k} | {m['accuracy']:.3f} | {m['precision']:.3f} | {m['recall']:.3f} | {m['f1']:.3f} | {m['tp']} | {m['fp']} | {m['fn']} | {m['tn']} |\n"
    return s


md = f"# Evaluation results (held-out test sets)\n\nText test set: {res['text_test_size']}\n\n## Messages (all)\n{table(res['text_all'])}\n"
md += f"## Arabic subset (n={res['arabic_subset']['n']})\n{table(res['arabic_subset'])}\n"
md += f"## English subset (n={res['english_subset']['n']})\n{table(res['english_subset'])}\n"
md += f"## URLs (n={res['url']['url_test_size']['n']})\n{table(res['url'])}\n"
(ROOT / 'results' / 'EVALUATION.md').write_text(md, encoding='utf-8')
print(md)
