import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.cluster import KMeans
from geopy.distance import geodesic

# Bounding box for high-density landmark area in Baku city centre
_LAT_BOUNDS = (40.355, 40.38)
_LON_BOUNDS = (49.82, 49.87)


def _encode(train_df, test_df):
    train_df = train_df.copy()
    test_df = test_df.copy()

    le = LabelEncoder()
    for raw_col, encoded_col in [
        ('Bill_of_Sale', 'Bill_of_Sale_Label'),
        ('Mortgage', 'Mortgage_Label'),
        ('Poster_Type', 'Poster_Type_Label'),
    ]:
        le.fit(train_df[raw_col])
        train_df[encoded_col] = le.transform(train_df[raw_col])
        test_df[encoded_col] = le.transform(test_df[raw_col])

    city_dummies_train = pd.get_dummies(train_df['City'], prefix='City', dtype=int).drop(columns=['City_Baku'])
    city_dummies_test = pd.get_dummies(test_df['City'], prefix='City', dtype=int)

    for col in city_dummies_train.columns:
        if col not in city_dummies_test.columns:
            city_dummies_test[col] = 0
    city_dummies_test = city_dummies_test[city_dummies_train.columns]

    drop_cols = ['Poster_Type', 'Bill_of_Sale', 'Mortgage', 'City']
    train_df = pd.concat([train_df.drop(columns=drop_cols), city_dummies_train], axis=1)
    test_df = pd.concat([test_df.drop(columns=drop_cols), city_dummies_test], axis=1)

    return train_df, test_df


def _scale_area(train_df, test_df):
    scaler = StandardScaler()
    train_df = train_df.copy()
    test_df = test_df.copy()
    train_df['Scaled_Area_m2'] = scaler.fit_transform(train_df[['Area_m2']])
    test_df['Scaled_Area_m2'] = scaler.transform(test_df[['Area_m2']])
    return train_df, test_df


def _landmark_centroid(wiki_path, tripsome_path):
    wiki = pd.read_excel(wiki_path)
    tripsome = pd.read_csv(tripsome_path)
    landmarks = pd.concat([wiki, tripsome], ignore_index=True)
    high_density = landmarks[
        (landmarks['Latitude'] >= _LAT_BOUNDS[0]) & (landmarks['Latitude'] <= _LAT_BOUNDS[1]) &
        (landmarks['Longitude'] >= _LON_BOUNDS[0]) & (landmarks['Longitude'] <= _LON_BOUNDS[1])
    ]
    return high_density['Latitude'].mean(), high_density['Longitude'].mean()


def _add_distance(df, centroid_lat, centroid_lon):
    df = df.copy()
    df['Distance_from_landmarks'] = df.apply(
        lambda row: geodesic(
            (row['Latitude'], row['Longitude']),
            (centroid_lat, centroid_lon)
        ).kilometers,
        axis=1,
    )
    return df


def _add_clusters(train_df, test_df, n_clusters=2):
    train_df = train_df.copy()
    test_df = test_df.copy()
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init='auto')
    kmeans.fit(train_df[['Distance_from_landmarks']])
    train_df['Clusters_km'] = kmeans.predict(train_df[['Distance_from_landmarks']])
    test_df['Clusters_km'] = kmeans.predict(test_df[['Distance_from_landmarks']])
    return train_df, test_df


def build_features(train_df, test_df, wiki_path, tripsome_path):
    train_df, test_df = _encode(train_df, test_df)
    train_df, test_df = _scale_area(train_df, test_df)

    centroid_lat, centroid_lon = _landmark_centroid(wiki_path, tripsome_path)
    train_df = _add_distance(train_df, centroid_lat, centroid_lon)
    test_df = _add_distance(test_df, centroid_lat, centroid_lon)

    train_df, test_df = _add_clusters(train_df, test_df)

    drop_cols = ['Latitude', 'Longitude', 'Area_m2', 'Distance_from_landmarks']
    train_df = train_df.drop(columns=drop_cols)
    test_df = test_df.drop(columns=[c for c in drop_cols if c in test_df.columns])

    return train_df, test_df
