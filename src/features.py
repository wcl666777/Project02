import numpy as np
import pandas as pd

from src.config import DAYS_EMPLOYED_ANOMALY


def build_app_features(df):
    df = df.copy()

    df['AGE_YEARS'] = -df['DAYS_BIRTH'] / 365

    df['DAYS_EMPLOYED_ANOM'] = (df['DAYS_EMPLOYED'] == DAYS_EMPLOYED_ANOMALY).astype(int)
    df['DAYS_EMPLOYED_REPL'] = df['DAYS_EMPLOYED'].replace(DAYS_EMPLOYED_ANOMALY, np.nan)
    df['EMPLOYED_YEARS'] = -df['DAYS_EMPLOYED_REPL'] / 365

    df['CREDIT_INCOME_RATIO'] = df['AMT_CREDIT'] / df['AMT_INCOME_TOTAL']
    df['ANNUITY_INCOME_RATIO'] = df['AMT_ANNUITY'] / df['AMT_INCOME_TOTAL']
    df['INCOME_PER_PERSON'] = df['AMT_INCOME_TOTAL'] / df['CNT_FAM_MEMBERS'].replace(0, np.nan)
    df['GOODS_PRICE_CREDIT_RATIO'] = df['AMT_GOODS_PRICE'] / df['AMT_CREDIT']

    sources = ['EXT_SOURCE_1', 'EXT_SOURCE_2', 'EXT_SOURCE_3']
    df['EXT_SOURCE_MEAN'] = df[sources].mean(axis=1)
    df['EXT_SOURCE_STD'] = df[sources].std(axis=1)
    df['EXT_SOURCE_MISSING'] = df[sources].isnull().sum(axis=1)

    doc_cols = [c for c in df.columns if c.startswith('FLAG_DOCUMENT_')]
    if doc_cols:
        df['DOC_FLAG_COUNT'] = df[doc_cols].sum(axis=1)

    df['SOCIAL_DEFAULT_RATIO'] = df['DEF_30_CNT_SOCIAL_CIRCLE'] / (df['OBS_30_CNT_SOCIAL_CIRCLE'] + 1)
    df['SOCIAL_DEFAULT_RATIO_60'] = df['DEF_60_CNT_SOCIAL_CIRCLE'] / (df['OBS_60_CNT_SOCIAL_CIRCLE'] + 1)

    df['CHILDREN_RATIO'] = df['CNT_CHILDREN'] / df['CNT_FAM_MEMBERS'].replace(0, np.nan)

    df['DAYS_ID_PUBLISH_AGE_GAP'] = df['DAYS_ID_PUBLISH'] - df['DAYS_BIRTH']

    df.drop(columns=['DAYS_EMPLOYED_REPL'], inplace=True)

    return df


def build_bureau_features(bureau):
    bureau = bureau.copy()

    bureau['_active'] = (bureau['CREDIT_ACTIVE'] == 'Active').astype(int)
    bureau['_closed'] = (bureau['CREDIT_ACTIVE'] == 'Closed').astype(int)

    agg_funcs = {
        'SK_ID_BUREAU': ['count'],
        'DAYS_CREDIT': ['mean', 'min', 'max'],
        'DAYS_CREDIT_ENDDATE': ['mean', 'min'],
        'AMT_CREDIT_SUM': ['mean', 'max', 'sum'],
        'AMT_CREDIT_SUM_DEBT': ['mean', 'max', 'sum'],
        'AMT_CREDIT_SUM_OVERDUE': ['mean', 'max'],
        'CREDIT_DAY_OVERDUE': ['max', 'mean'],
        'CNT_CREDIT_PROLONG': ['sum', 'mean'],
        'DAYS_ENDDATE_FACT': ['mean'],
        '_active': ['sum'],
        '_closed': ['sum'],
    }

    grouped = bureau.groupby('SK_ID_CURR').agg(agg_funcs)
    grouped.columns = ['bureau_' + '_'.join(col).strip() for col in grouped.columns.values]

    type_dummies = pd.get_dummies(bureau['CREDIT_TYPE'], prefix='bureau_type')
    type_agg = pd.concat([bureau[['SK_ID_CURR']], type_dummies], axis=1)
    type_agg = type_agg.groupby('SK_ID_CURR').sum()

    result = grouped.join(type_agg, on='SK_ID_CURR').reset_index()
    return result


def build_prev_features(prev):
    prev = prev.copy()

    prev['_approved'] = (prev['NAME_CONTRACT_STATUS'] == 'Approved').astype(int)
    prev['_refused'] = (prev['NAME_CONTRACT_STATUS'] == 'Refused').astype(int)
    prev['_canceled'] = (prev['NAME_CONTRACT_STATUS'] == 'Canceled').astype(int)

    agg_funcs = {
        'SK_ID_PREV': ['count'],
        'AMT_CREDIT': ['mean', 'max', 'min', 'sum'],
        'AMT_ANNUITY': ['mean', 'max'],
        'AMT_DOWN_PAYMENT': ['mean'],
        'AMT_APPLICATION': ['mean'],
        'AMT_GOODS_PRICE': ['mean'],
        'DAYS_DECISION': ['mean', 'min'],
        'DAYS_FIRST_DRAWING': ['mean'],
        'DAYS_FIRST_DUE': ['mean'],
        'CNT_PAYMENT': ['mean'],
        '_approved': ['mean'],
        '_refused': ['mean'],
        '_canceled': ['mean'],
    }

    grouped = prev.groupby('SK_ID_CURR').agg(agg_funcs)
    grouped.columns = ['prev_' + '_'.join(col).strip() for col in grouped.columns.values]

    result = grouped.reset_index()
    return result
