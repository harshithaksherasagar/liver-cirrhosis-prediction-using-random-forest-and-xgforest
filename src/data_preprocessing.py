import pandas as pd
from sklearn.preprocessing import LabelEncoder

def load_data(path):
    df = pd.read_csv(path)
    print("Dataset Columns:\n", df.columns)
    return df

def preprocess_data(df):
    # Drop missing values and create copy
    df = df.dropna().copy()

    # Encode gender
    if 'gender' in df.columns:
        le = LabelEncoder()
        df['gender'] = le.fit_transform(df['gender'])
        df['gender'] = df['gender'].astype(int)   # force int type

    # Convert target 1/2 -> 1/0
    df['is_patient'] = df['is_patient'].apply(lambda x: 1 if x == 1 else 0)

    # Convert entire dataframe to numeric (VERY IMPORTANT)
    df = df.apply(pd.to_numeric)

    y = df['is_patient']
    X = df.drop('is_patient', axis=1)

    return X, y