import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, 'data')
OUTPUT_DIR = os.path.join(BASE_DIR, 'output')

TRAIN_PATH = os.path.join(DATA_DIR, 'application_train.csv')
TEST_PATH = os.path.join(DATA_DIR, 'application_test.csv')
BUREAU_PATH = os.path.join(DATA_DIR, 'bureau.csv')
PREV_PATH = os.path.join(DATA_DIR, 'previous_application.csv')

os.makedirs(OUTPUT_DIR, exist_ok=True)

RANDOM_SEED = 42
N_FOLDS = 5
DAYS_EMPLOYED_ANOMALY = 365243

LGB_PARAMS = {
    'objective': 'binary',
    'metric': 'auc',
    'boosting_type': 'gbdt',
    'n_estimators': 10000,
    'learning_rate': 0.05,
    'num_leaves': 34,
    'colsample_bytree': 0.8,
    'subsample': 0.8,
    'subsample_freq': 1,
    'reg_alpha': 0.1,
    'reg_lambda': 0.1,
    'min_child_samples': 50,
    'random_state': RANDOM_SEED,
    'verbose': -1,
}

STOPPING_ROUNDS = 100

CAT_COLUMNS = [
    'NAME_CONTRACT_TYPE', 'CODE_GENDER', 'FLAG_OWN_CAR', 'FLAG_OWN_REALTY',
    'NAME_TYPE_SUITE', 'NAME_INCOME_TYPE', 'NAME_EDUCATION_TYPE',
    'NAME_FAMILY_STATUS', 'NAME_HOUSING_TYPE', 'OCCUPATION_TYPE',
    'ORGANIZATION_TYPE', 'WEEKDAY_APPR_PROCESS_START',
    'HOUSETYPE_MODE', 'WALLSMATERIAL_MODE', 'EMERGENCYSTATE_MODE',
    'FONDKAPREMONT_MODE',
]
