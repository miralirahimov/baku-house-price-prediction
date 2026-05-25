import re
import pandas as pd
from sklearn.ensemble import IsolationForest

COLUMN_RENAME = {
    '_Id': 'ID',
    'Price': 'Price_AZN',
    'Ünvan': 'Location',
    'Yeniləndi': 'Update_date',
    'Mərtəbə': 'Floor',
    'Sahə': 'Area_m2',
    'Otaq Sayı': 'Room_Count',
    'Kupça': 'Bill_of_Sale',
    'İpoteka': 'Mortgage',
    'Seher': 'City',
}

KEEP_COLS = [
    'Price_AZN', 'Poster_Type', 'Floor', 'Area_m2', 'Room_Count',
    'Bill_of_Sale', 'Mortgage', 'City', 'Latitude', 'Longitude',
]


def load_data(train_path, test_path):
    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)
    return train, test


def prepare(df):
    df = df.copy()
    df.columns = [col.title() for col in df.columns]
    df = df.rename(columns=COLUMN_RENAME)
    df = df.drop(columns=['Price_Currency'], errors='ignore')
    df = df[[c for c in KEEP_COLS if c in df.columns]]

    df[['Floor_Level', 'Max_Floor_Level']] = df['Floor'].str.split(' / ', expand=True)
    df['Floor_Level'] = pd.to_numeric(df['Floor_Level'])
    df['Max_Floor_Level'] = pd.to_numeric(df['Max_Floor_Level'])
    df = df.drop('Floor', axis=1)

    strip_non_num = lambda x: re.sub(r'^\D+|\D+$', '', x) if isinstance(x, str) else x
    df['Area_m2'] = pd.to_numeric(df['Area_m2'].apply(strip_non_num))

    df['Poster_Type'] = df['Poster_Type'].replace({'vasitəçi (agent)': 'agent', 'mülkiyyətçi': 'owner'})
    df['Bill_of_Sale'] = df['Bill_of_Sale'].replace({'var': 'yes', 'yoxdur': 'no'})
    df['Mortgage'] = df['Mortgage'].replace({'var': 'yes', 'yoxdur': 'no'})
    df['City'] = df['City'].replace({'baki': 'Baku', 'xirdalan': 'Khirdalan', 'sumqayit': 'Sumgait'})

    for col in df.select_dtypes('object').columns:
        df[col] = df[col].str.strip()

    return df.dropna(subset=['Bill_of_Sale']).reset_index(drop=True)


def add_floor_ratio(df):
    df = df.copy()
    df['Floor_Ratio'] = df['Floor_Level'] / df['Max_Floor_Level']
    return df.drop(columns=['Floor_Level', 'Max_Floor_Level'])


def remove_outliers(df):
    features = ['Price_AZN', 'Area_m2', 'Room_Count', 'Floor_Ratio']
    iso = IsolationForest(contamination=0.1, random_state=69)
    mask = iso.fit_predict(df[features]) == 1
    return df[mask].reset_index(drop=True)


def filter_geo_outliers(df):
    return df[
        (df['Latitude'] > 40) & (df['Latitude'] < 41) &
        (df['Longitude'] > 49)
    ].reset_index(drop=True)
