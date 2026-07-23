import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
import lightgbm as lgb
import warnings
warnings.filterwarnings('ignore')

from src.config import (
    OUTPUT_DIR, RANDOM_SEED, N_FOLDS, LGB_PARAMS,
    STOPPING_ROUNDS, CAT_COLUMNS,
)
from src.preprocess import encode_categorical, fill_missing
from src.features import build_app_features, build_bureau_features, build_prev_features


def train_and_predict(app_train, app_test, bureau, prev):
    print('=' * 60)
    print('Step 1: Feature engineering')
    print('=' * 60)

    target = app_train['TARGET']
    train_id = app_train['SK_ID_CURR']
    test_id = app_test['SK_ID_CURR']

    app_train = build_app_features(app_train)
    app_test = build_app_features(app_test)

    print('  Aggregating bureau table...')
    bureau_features = build_bureau_features(bureau)

    print('  Aggregating previous applications...')
    prev_features = build_prev_features(prev)

    print('  Merging features...')
    app_train = app_train.merge(bureau_features, on='SK_ID_CURR', how='left')
    app_train = app_train.merge(prev_features, on='SK_ID_CURR', how='left')
    app_test = app_test.merge(bureau_features, on='SK_ID_CURR', how='left')
    app_test = app_test.merge(prev_features, on='SK_ID_CURR', how='left')

    drop_cols = ['SK_ID_CURR']
    app_train.drop(columns=[c for c in drop_cols if c in app_train.columns], inplace=True)
    app_test.drop(columns=[c for c in drop_cols if c in app_test.columns], inplace=True)

    print(f'  Train shape: {app_train.shape}, Test shape: {app_test.shape}')

    print()
    print('=' * 60)
    print('Step 2: Preprocessing')
    print('=' * 60)

    cat_cols = [c for c in CAT_COLUMNS if c in app_train.columns]
    app_train, app_test, _ = encode_categorical(app_train, app_test, cat_cols)
    print(f'  Encoded {len(cat_cols)} categorical columns')

    app_train = fill_missing(app_train)
    app_test = fill_missing(app_test)

    X = app_train.drop(columns=['TARGET'])
    y = target

    missing_in_test = set(X.columns) - set(app_test.columns)
    for col in missing_in_test:
        app_test[col] = 0
    extra_in_test = set(app_test.columns) - set(X.columns)
    app_test.drop(columns=list(extra_in_test), inplace=True)

    X_test = app_test[X.columns]

    print(f'  Final feature count: {X.shape[1]}')

    print()
    print('=' * 60)
    print('Step 3: Model comparison (single fold)')
    print('=' * 60)

    X_tr, X_val, y_tr, y_val = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_SEED, stratify=y
    )

    print('  Training LogisticRegression...')
    lr = LogisticRegression(max_iter=2000, random_state=RANDOM_SEED, n_jobs=-1)
    lr.fit(X_tr, y_tr)
    lr_pred = lr.predict_proba(X_val)[:, 1]
    lr_auc = roc_auc_score(y_val, lr_pred)
    print(f'  LogisticRegression AUC: {lr_auc:.4f}')

    print('  Training LightGBM...')
    lgb_model = lgb.LGBMClassifier(**LGB_PARAMS)
    lgb_model.fit(
        X_tr, y_tr,
        eval_set=[(X_val, y_val)],
        eval_metric='auc',
        callbacks=[lgb.early_stopping(STOPPING_ROUNDS), lgb.log_evaluation(0)],
    )
    lgb_pred = lgb_model.predict_proba(X_val)[:, 1]
    lgb_auc = roc_auc_score(y_val, lgb_pred)
    print(f'  LightGBM AUC: {lgb_auc:.4f}')

    comparison_path = os.path.join(OUTPUT_DIR, 'model_comparison.txt')
    with open(comparison_path, 'w', encoding='utf-8') as f:
        f.write('Model Comparison (single fold)\n')
        f.write('=' * 40 + '\n')
        f.write(f'LogisticRegression AUC: {lr_auc:.4f}\n')
        f.write(f'LightGBM AUC:          {lgb_auc:.4f}\n')
        f.write(f'Improvement:           {lgb_auc - lr_auc:.4f}\n')
    print(f'  Saved to: {comparison_path}')

    print()
    print('=' * 60)
    print(f'Step 4: LightGBM {N_FOLDS}-fold cross validation')
    print('=' * 60)

    folds = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_SEED)
    oof_preds = np.zeros(len(X))
    test_preds = np.zeros(len(X_test))
    feature_importance = pd.DataFrame()
    fold_scores = []

    for fold, (train_idx, valid_idx) in enumerate(folds.split(X, y)):
        print(f'\n  Fold {fold + 1}/{N_FOLDS}')

        X_tr_f, X_val_f = X.iloc[train_idx], X.iloc[valid_idx]
        y_tr_f, y_val_f = y.iloc[train_idx], y.iloc[valid_idx]

        model = lgb.LGBMClassifier(**LGB_PARAMS)
        model.fit(
            X_tr_f, y_tr_f,
            eval_set=[(X_val_f, y_val_f)],
            eval_metric='auc',
            callbacks=[lgb.early_stopping(STOPPING_ROUNDS), lgb.log_evaluation(50)],
        )

        oof_preds[valid_idx] = model.predict_proba(X_val_f)[:, 1]
        test_preds += model.predict_proba(X_test)[:, 1] / N_FOLDS

        fold_importance = pd.DataFrame({
            'feature': X.columns,
            'importance': model.feature_importances_,
            'fold': fold + 1,
        })
        feature_importance = pd.concat([feature_importance, fold_importance], axis=0)

        fold_auc = roc_auc_score(y_val_f, oof_preds[valid_idx])
        fold_scores.append(fold_auc)
        print(f'  Fold {fold + 1} AUC: {fold_auc:.4f}')

    oof_auc = roc_auc_score(y, oof_preds)
    print(f'\n  OOF AUC: {oof_auc:.4f}')
    print(f'  Fold scores: {[f"{s:.4f}" for s in fold_scores]}')
    print(f'  Mean +/- Std: {np.mean(fold_scores):.4f} +/- {np.std(fold_scores):.4f}')

    print()
    print('=' * 60)
    print('Step 5: Saving results')
    print('=' * 60)

    mean_importance = (
        feature_importance.groupby('feature')['importance']
        .mean()
        .sort_values(ascending=False)
    )

    plt.figure(figsize=(12, 8))
    top_n = 25
    mean_importance.head(top_n).plot(kind='barh')
    plt.gca().invert_yaxis()
    plt.title(f'Top {top_n} Feature Importance (LightGBM)', fontsize=14)
    plt.xlabel('Mean Importance', fontsize=12)
    plt.tight_layout()
    importance_path = os.path.join(OUTPUT_DIR, 'feature_importance.png')
    plt.savefig(importance_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'  Feature importance -> {importance_path}')

    submission = pd.DataFrame({'SK_ID_CURR': test_id, 'TARGET': test_preds})
    submission_path = os.path.join(OUTPUT_DIR, 'submission.csv')
    submission.to_csv(submission_path, index=False)
    print(f'  Submission -> {submission_path}')
    print(f'  Prediction mean: {test_preds.mean():.4f}')

    print()
    print('=' * 60)
    print('Done!')
    print('=' * 60)

    return oof_auc, fold_scores, submission
