"""Train, compare and save the PhishGuard models:  python train_model.py"""
import json
from pathlib import Path

from training import train_and_evaluate

ROOT = Path(__file__).resolve().parent

if __name__ == '__main__':
    res = train_and_evaluate(verbose=True, save=True)
    summary = {k: res[k] for k in ('text_cv', 'text_best', 'text_test', 'url_cv', 'url_best', 'url_test')}
    (ROOT / 'results').mkdir(exist_ok=True)
    (ROOT / 'results' / 'training_summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
    print('Models saved to model/. Summary in results/training_summary.json')
    print('Run python evaluate.py for the full before/after comparison.')
