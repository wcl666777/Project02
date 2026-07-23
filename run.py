import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
from src.config import TRAIN_PATH, TEST_PATH, BUREAU_PATH, PREV_PATH
from src.train import train_and_predict


if __name__ == '__main__':
    print('Loading data...')
    app_train = pd.read_csv(TRAIN_PATH)
    app_test = pd.read_csv(TEST_PATH)
    bureau = pd.read_csv(BUREAU_PATH)
    prev = pd.read_csv(PREV_PATH)

    print(f'  Train: {app_train.shape}')
    print(f'  Test:  {app_test.shape}')
    print(f'  Bureau: {bureau.shape}')
    print(f'  Prev:  {prev.shape}')
    print()

    train_and_predict(app_train, app_test, bureau, prev)
