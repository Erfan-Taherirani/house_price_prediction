import numpy as np
from sklearn.datasets import fetch_california_housing


def load_california_housing():
    data = fetch_california_housing(as_frame=True) # load dataset
    df = data.frame

    # fix data types
    df['HouseAge'] = df['HouseAge'].astype(np.int64)
    
    return df
