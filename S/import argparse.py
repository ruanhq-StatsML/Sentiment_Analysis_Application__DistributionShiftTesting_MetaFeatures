"""
Comparing the predictive efficiency of the meta-features built on the extracted embeddings.
"""
import argparse
import hashlib
import json
from collections import Counter
from itertools import product
from pathlib import Path
from utils import * #import the meta feature generations
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold, KFold, GroupKFold
from sklearn.neural_network import MLPRegressor, MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import QuantileTransformer, StandardScaler
from ood_vimp_wrapper
EMBEDDINGS = {'minilm': 'sentence-transformers/all-MiniLM-L6-v2',
              'leaf': 'MongoDB/mdbr-leaf-ir', 'mpnet': 'sentence-transformers/all-mpnet-base-v2'}
DATASETS = {'emotion': ['minilm'], 'chronoberg': ['leaf', 'mpnet']}
SPACY = ['char_len', 'word_count', 'space_ratio', 'digit_ratio', 'upper_ratio', 'token_count', 'sent_count',
         'avg_token_len', 'avg_sent_len', 'type_token_ratio', 'hapax_ratio', 'punct_ratio', 'exclam_ratio',
         'question_ratio', 'noun_ratio', 'verb_ratio', 'entity_density', 'avg_dep_depth', 'max_dep_depth',
         'avg_dep_distance', 'neg_ratio', 'clause_ratio', 'hedge_ratio', 'contrast_ratio', 'modal_ratio']
VADER = ['vader_neg', 'vader_neu', 'vader_pos', 'vader_compound', 'polar_gap', 'sentiment_std']
FEATURE_REGISTRY = {'Z': [], 'Z+spaCy': SPACY, 'Z+VADER': VADER, 'Z+both': SPACY + VADER}
# Each registry entry is a factory(reg, seed) returning a fresh sklearn estimator.
MODEL_REGISTRY = {
    'linear': lambda reg, seed: Ridge(alpha=1.) if reg else LogisticRegression(C=.01, max_iter=500),
    'rf': lambda reg, seed: (RandomForestRegressor if reg else RandomForestClassifier)(
        n_estimators=150, max_features='sqrt', random_state=seed, n_jobs=4),
    'xgb': lambda reg, seed: getattr(__import__('xgboost'), 'XGBRegressor' if reg else 'XGBClassifier')(
        n_estimators=150, max_depth=5, learning_rate=.15, random_state=seed, n_jobs=4),
    'lgb': lambda reg, seed: getattr(__import__('lightgbm'), 'LGBMRegressor' if reg else 'LGBMClassifier')(
        n_estimators=150, max_depth=5, learning_rate=.1, random_state=seed, n_jobs=4, verbosity=-1),
    'mlp': lambda reg, seed: (MLPRegressor if reg else MLPClassifier)(
        hidden_layer_sizes=(64,), max_iter=400, alpha=1e-4, random_state=seed),
}


    texts = df.text.astype(str).tolist()
    key = hashlib.sha256(json.dumps(texts, ensure_ascii=False).encode()).hexdigest()[:12]
    mf = path/f'{name}_{key}_meta.parquet'
    if mf.exists():
        M = pd.read_parquet(mf)
    else:
        import spacy
        from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
        nlp = spacy.load('en_core_web_sm', disable=['lemmatizer']); vader = SentimentIntensityAnalyzer()
        neg = {'no','not',"n't",'never','neither','nor','nobody','nothing','nowhere','none'}
        clause = {'advcl','ccomp','xcomp','relcl','acl','csubj','csubjpass'}
        hedge = {'perhaps','maybe','possibly','probably','apparently','seem','somewhat'}
        contrast = {'but','however','although','though','nevertheless','whereas','yet'}
        rows = []
        for doc in nlp.pipe(texts, batch_size=128, n_process=n_process):
            s = doc.text; nc = max(len(s),1); toks = [t for t in doc if not t.is_space]
            words = [t for t in toks if not t.is_punct]; sents = list(doc.sents)
            nt, ns = max(len(toks),1), max(len(sents),1)
            freq = Counter(t.lower_ for t in words if t.is_alpha)
            depth = [sum(1 for _ in t.ancestors) for t in words]
            dist = [abs(t.i-t.head.i) for t in words if t.head != t]
            v = vader.polarity_scores(s); sc = [vader.polarity_scores(x.text)['compound'] for x in sents]
            rows.append(dict(char_len=len(s), word_count=len(s.split()), space_ratio=s.count(' ')/nc,
                digit_ratio=sum(c.isdigit() for c in s)/nc, upper_ratio=sum(c.isupper() for c in s)/nc,
                token_count=len(toks), sent_count=len(sents), avg_token_len=sum(len(t.text) for t in toks)/nt,
                avg_sent_len=len(toks)/ns, type_token_ratio=len(freq)/max(sum(freq.values()),1),
                hapax_ratio=sum(c==1 for c in freq.values())/max(len(freq),1), punct_ratio=sum(t.is_punct for t in toks)/nt,
                exclam_ratio=sum(t.text=='!' for t in toks)/nt, question_ratio=sum(t.text=='?' for t in toks)/nt,
                noun_ratio=sum(t.pos_=='NOUN' for t in toks)/nt, verb_ratio=sum(t.pos_=='VERB' for t in toks)/nt,
                entity_density=len(doc.ents)/nt, avg_dep_depth=np.mean(depth) if depth else 0., max_dep_depth=max(depth,default=0),
                avg_dep_distance=np.mean(dist) if dist else 0., neg_ratio=sum(t.dep_=='neg' or t.lower_ in neg for t in toks)/nt,
                clause_ratio=sum(t.dep_ in clause for t in toks)/nt, hedge_ratio=sum(t.lower_ in hedge for t in toks)/nt,
                contrast_ratio=sum(t.lower_ in contrast for t in toks)/nt, modal_ratio=sum(t.tag_=='MD' for t in toks)/nt,
                vader_neg=v['neg'], vader_neu=v['neu'], vader_pos=v['pos'], vader_compound=v['compound'],
                polar_gap=v['pos']-v['neg'], sentiment_std=np.std(sc) if sc else 0.))
        M = pd.DataFrame(rows); M.to_parquet(mf, index=False)
    Z = {}
    for alias in aliases or DATASETS[dataset]:
        p = path/f'{name}_{key}_{alias}.npy'
        if not p.exists():
            from sentence_transformers import SentenceTransformer
            z = SentenceTransformer(EMBEDDINGS[alias], device=device).encode(
                texts, batch_size=64, normalize_embeddings=True, show_progress_bar=True)
            np.save(p, z)
        Z[alias] = np.load(p)
    return df, Z, M


def CV_MSE_wrapper(Z, M, y, model_registry=MODEL_REGISTRY, feature_registry=FEATURE_REGISTRY,
                   reg=False, n_splits=5, seed=0, pca_dim=None, groups=None):
    """Return one DataFrame row per (embedding, head, feature configuration).
    Same folds for all configurations; every transformation is fitted on train only.
    Default stratified 5-fold; continuous y stratified by quantile bins when possible.
    Optional groups keep related texts together (e.g., ChronoBerg blocks).
    """
    y = np.asarray(y, dtype=float if reg else int).ravel(); M = pd.DataFrame(M).reset_index(drop=True)
    if not reg and set(np.unique(y)) != {0,1}:
        raise ValueError('Binary classification requires labels 0 and 1')
    labels = np.asarray(pd.qcut(y, q=5, labels=False, duplicates='drop')) if reg else y
    stratify = not pd.isna(labels).any() and np.unique(labels).size > 1 and np.unique(labels,return_counts=True)[1].min() >= n_splits
    if groups is not None:
        cv = StratifiedGroupKFold(n_splits, shuffle=True, random_state=seed) if stratify else GroupKFold(n_splits)
        splits = list(cv.split(M, labels if stratify else y, groups))
    else:
        cv = StratifiedKFold(n_splits, shuffle=True, random_state=seed) if stratify else KFold(n_splits, shuffle=True, random_state=seed)
        splits = list(cv.split(M, labels if stratify else y))
    rows = []
    for emb, z in Z.items():
        z = np.asarray(z, dtype=float)
        if len(z) != len(y) or len(M) != len(y):
            raise ValueError('Embedding, features and labels must be row-aligned')
        loss = {(h,v): [] for h,v in product(model_registry, feature_registry)}
        logloss = {(h,v): [] for h,v in loss}
        for tr, te in splits:
            ztr, zte = z[tr], z[te]
            if pca_dim:
                pca = PCA(min(pca_dim,len(tr),z.shape[1]), random_state=seed).fit(ztr)
                ztr, zte = pca.transform(ztr), pca.transform(zte)
            mt = QuantileTransformer(n_quantiles=min(1000,len(tr)), output_distribution='normal', random_state=seed).fit(M.iloc[tr])
            mtr, mte = mt.transform(M.iloc[tr]), mt.transform(M.iloc[te])
            for (h,v) in loss:
                ix = M.columns.get_indexer(feature_registry[v]); assert (ix>=0).all(), 'Missing meta-feature'
                Xtr, Xte = np.c_[ztr,mtr[:,ix]], np.c_[zte,mte[:,ix]]
                model = make_pipeline(StandardScaler(), model_registry[h](reg,seed)).fit(Xtr,y[tr])
                p = model.predict(Xte) if reg else model.predict_proba(Xte)[:,list(model.classes_).index(1)]
                loss[h,v].extend((y[te]-p)**2)
                if not reg:
                    p = np.clip(p,1e-7,1-1e-7)
                    logloss[h,v].extend(-y[te]*np.log(p)-(1-y[te])*np.log(1-p))
        for h,v in loss:
            mse, base = np.mean(loss[h,v]), np.mean(loss[h,'Z'])
            row = dict(embedding=emb, model=h, features=v, mse=mse, delta_mse=base-mse,
                       mse_gain_pct=100*(base-mse)/base if base else np.nan)
            if not reg:
                row.update(logloss=np.mean(logloss[h,v]), delta_logloss=np.mean(logloss[h,'Z'])-np.mean(logloss[h,v]))
            rows.append(row)
    return pd.DataFrame(rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('datasets', nargs='*', default=list(DATASETS), choices=list(DATASETS))
    parser.add_argument('--heads', nargs='+', default=['linear','rf','xgb','lgb','mlp'], choices=list(MODEL_REGISTRY))
    parser.add_argument('--pca', type=int, default=None)
    parser.add_argument('--grouped', action='store_true')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--output', default='meta_embed_cv_results.csv')
    a = parser.parse_args(); results = []
    for name in a.datasets:
        df, Z, M = extract_embedding(name, device=a.device)
        result = CV_MSE_wrapper(Z, M, df.y, model_registry={k:MODEL_REGISTRY[k] for k in a.heads},
                                reg=name=='chronoberg', pca_dim=a.pca, groups=df.get('group') if a.grouped else None)
        results.append(result.assign(dataset=name))
    result = pd.concat(results, ignore_index=True); print(result.round(5).to_string(index=False))
    result.to_csv(a.output, index=False)


#Input the meta_df as the columns have the meta features
#for the list of the features whose the 
#Store for B = 10 times repeatedly here.
def compare_perf(spacy_meta, emb_df, meta_df,
    model_m = 'rf_regressor',
    test_size = 0.3, B = 10):
    n, p + 1 = emb_X.shape
    for i in range(B):
        #Then incorporate the next step here:
        for tr, te in StratifiedKFold(n_folds = 5,
            random_seed = 1000 + i).split(emb_df_X, emb_df_Y, meta_df)
            #do the prediction 
            model_fit_embedding_only
            model_fit_meta_only 
            model_fit_with_meta






