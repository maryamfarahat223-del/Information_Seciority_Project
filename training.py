"""Dataset loading, train/test split, model comparison and training for PhishGuard."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score, accuracy_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from text_utils import normalize_text
from url_features import url_feature_vector

ROOT = Path(__file__).resolve().parent
SEED = 42


def load_text_splits():
    """Original 77 classroom examples always go to TRAIN. Everything else is split 80/20 (stratified by source+label)."""
    orig = pd.read_csv(ROOT / 'data' / 'training_examples.csv'); orig['label'] = orig['label'].replace({'legitimate': 'legit'}); orig['source'] = 'original_classroom'
    ar = pd.read_csv(ROOT / 'data' / 'arabic_examples.csv'); ar['source'] = 'arabic_handwritten'
    big = pd.read_csv(ROOT / 'data' / 'text_dataset.csv')
    rest = pd.concat([big, ar], ignore_index=True).drop_duplicates('text')
    rest = rest[~rest['text'].isin(set(orig['text']))]
    strat = rest['source'] + '|' + rest['label']
    tr, te = train_test_split(rest, test_size=0.2, random_state=SEED, stratify=strat)
    train = pd.concat([orig, tr], ignore_index=True)
    return train.reset_index(drop=True), te.reset_index(drop=True)


def load_url_splits():
    d = pd.read_csv(ROOT / 'data' / 'url_dataset.csv').drop_duplicates('url')
    tr, te = train_test_split(d, test_size=0.25, random_state=SEED, stratify=d['label'])
    return tr.reset_index(drop=True), te.reset_index(drop=True)


def text_candidates():
    def feats():
        return FeatureUnion([
            ('word', TfidfVectorizer(ngram_range=(1, 2), max_features=40000, sublinear_tf=True, min_df=2)),
            ('char', TfidfVectorizer(analyzer='char_wb', ngram_range=(2, 5), max_features=60000, sublinear_tf=True, min_df=2)),
        ])
    return {
        'Original: TF-IDF words + LogReg (baseline)': Pipeline([('tfidf', TfidfVectorizer(ngram_range=(1, 2), max_features=5000, sublinear_tf=True)),
                                                               ('clf', LogisticRegression(max_iter=1200, class_weight='balanced', random_state=SEED))]),
        'TF-IDF word+char + LogReg': Pipeline([('f', feats()), ('clf', LogisticRegression(max_iter=2000, class_weight='balanced', C=10, random_state=SEED))]),
        'TF-IDF word+char + Naive Bayes': Pipeline([('f', feats()), ('clf', MultinomialNB(alpha=0.05))]),
        'TF-IDF word+char + Linear SVM (calibrated)': Pipeline([('f', feats()), ('clf', CalibratedClassifierCV(LinearSVC(class_weight='balanced', C=1.0), cv=3))]),
        'TF-IDF word+char + Random Forest': Pipeline([('f', feats()), ('clf', RandomForestClassifier(n_estimators=300, class_weight='balanced', n_jobs=-1, random_state=SEED))]),
    }


def url_candidates():
    return {
        'URL features + LogReg': Pipeline([('s', StandardScaler()), ('clf', LogisticRegression(max_iter=2000, class_weight='balanced', random_state=SEED))]),
        'URL features + Random Forest': RandomForestClassifier(n_estimators=300, class_weight='balanced', random_state=SEED, n_jobs=-1),
        'URL features + Gradient Boosting': GradientBoostingClassifier(random_state=SEED),
    }


def metrics(y_true, y_pred):
    y_true = np.array(y_true); y_pred = np.array(y_pred)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=['legit', 'phishing']).ravel()
    return {'accuracy': round(accuracy_score(y_true, y_pred), 4),
            'precision': round(precision_score(y_true, y_pred, pos_label='phishing', zero_division=0), 4),
            'recall': round(recall_score(y_true, y_pred, pos_label='phishing', zero_division=0), 4),
            'f1': round(f1_score(y_true, y_pred, pos_label='phishing', zero_division=0), 4),
            'tn': int(tn), 'fp': int(fp), 'fn': int(fn), 'tp': int(tp)}


def train_and_evaluate(verbose=True, save=False):
    """Compare models by 5-fold CV on the TRAIN split only, pick best F1, fit on train, evaluate once on TEST."""
    log = print if verbose else (lambda *a, **k: None)
    out = {'text_cv': {}, 'url_cv': {}}
    train, test = load_text_splits()
    Xtr = train['text'].astype(str).map(normalize_text); ytr = train['label']
    Xte = test['text'].astype(str).map(normalize_text)
    log(f'Text: train={len(train)} test={len(test)}')
    skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
    best_name, best_f1 = None, -1
    for name, pipe in text_candidates().items():
        pred = cross_val_predict(pipe, Xtr, ytr, cv=skf)
        f1 = f1_score(ytr, pred, pos_label='phishing')
        out['text_cv'][name] = round(f1, 4)
        log(f'  CV F1 {f1:.4f}  {name}')
        if not name.startswith('Original') and f1 > best_f1:
            best_name, best_f1 = name, f1
    text_model = text_candidates()[best_name].fit(Xtr, ytr)
    out.update(text_model=text_model, text_best=best_name, text_test=metrics(test['label'], text_model.predict(Xte)))
    log('Best text model:', best_name, out['text_test'])

    utr, ute = load_url_splits()
    Utr = np.array([url_feature_vector(u) for u in utr['url']]); Ute = np.array([url_feature_vector(u) for u in ute['url']])
    best_name, best_f1 = None, -1
    for name, m in url_candidates().items():
        pred = cross_val_predict(m, Utr, utr['label'], cv=skf)
        f1 = f1_score(utr['label'], pred, pos_label='phishing')
        out['url_cv'][name] = round(f1, 4)
        log(f'  URL CV F1 {f1:.4f}  {name}')
        if f1 > best_f1:
            best_name, best_f1 = name, f1
    url_model = url_candidates()[best_name].fit(Utr, utr['label'])
    out.update(url_model=url_model, url_best=best_name, url_test=metrics(ute['label'], url_model.predict(Ute)))
    log('Best URL model:', best_name, out['url_test'])
    if save:
        (ROOT / 'model').mkdir(exist_ok=True)
        joblib.dump(text_model, ROOT / 'model' / 'phishing_text_model.joblib')
        joblib.dump(url_model, ROOT / 'model' / 'url_model.joblib')
    return out
