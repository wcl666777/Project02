import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder


def encode_categorical(df_train, df_test, cat_columns):
    encoders = {}
    for col in cat_columns:
        if col not in df_train.columns:
            continue
        df_train[col] = df_train[col].astype(str)
        df_test[col] = df_test[col].astype(str)

        le = LabelEncoder()
        le.fit(df_train[col])
        encoders[col] = le

        seen = set(le.classes_)
        df_train[col] = le.transform(df_train[col])
        df_test[col] = df_test[col].apply(lambda x: le.transform([x])[0] if x in seen else -1)

    return df_train, df_test, encoders


def fill_missing(df):
    df = df.replace([np.inf, -np.inf], np.nan)
    for col in df.columns:
        if col in ('SK_ID_CURR', 'TARGET'):
            continue
        null_count = df[col].isnull().sum()
        if null_count > 0:
            med = df[col].median()
            if pd.isna(med):
                df[col] = df[col].fillna(0)
            else:
                df[col] = df[col].fillna(med)
    return df
