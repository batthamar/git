import pandas as pd
import pygeohash as pgh

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import HistGradientBoostingRegressor

# =====================================================
# LOAD TRAINING DATA
# =====================================================

train_df = pd.read_csv("train.csv")

# =====================================================
# FEATURE ENGINEERING
# =====================================================

# Time features
train_df[['hour', 'minute']] = (
    train_df['timestamp']
    .str.split(':', expand=True)
    .astype(int)
)

# Geohash -> Latitude Longitude
train_df['latitude'] = train_df['geohash'].apply(
    lambda x: pgh.decode(x)[0]
)

train_df['longitude'] = train_df['geohash'].apply(
    lambda x: pgh.decode(x)[1]
)

# Drop unused columns
train_df.drop(
    columns=['timestamp', 'geohash'],
    inplace=True
)

# =====================================================
# TRAIN / TARGET SPLIT
# =====================================================

X_train = train_df.drop('demand', axis=1)
y_train = train_df['demand']

# =====================================================
# FEATURE TYPES
# =====================================================

numeric_features = [
    'day',
    'NumberofLanes',
    'Temperature',
    'hour',
    'minute',
    'latitude',
    'longitude'
]

categorical_features = [
    'RoadType',
    'LargeVehicles',
    'Landmarks',
    'Weather'
]

# =====================================================
# NUMERIC PIPELINE
# =====================================================

numeric_transformer = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

# =====================================================
# CATEGORICAL PIPELINE
# =====================================================

categorical_transformer = Pipeline([
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', OneHotEncoder(handle_unknown='ignore'))
])

# =====================================================
# COMBINED PREPROCESSOR
# =====================================================

preprocessor = ColumnTransformer([
    ('num', numeric_transformer, numeric_features),
    ('cat', categorical_transformer, categorical_features)
])

# =====================================================
# FAST MODEL
# =====================================================

model = Pipeline([
    ('preprocessor', preprocessor),
    ('regressor', HistGradientBoostingRegressor(
        learning_rate=0.05,
        max_iter=200,
        max_depth=8,
        random_state=42
    ))
])

# =====================================================
# TRAIN MODEL
# =====================================================

print("Training started...")

model.fit(X_train, y_train)

print("Training completed!")

# =====================================================
# LOAD TEST DATA
# =====================================================

test_df = pd.read_csv("test.csv")

submission_index = test_df['Index']

# Time features
test_df[['hour', 'minute']] = (
    test_df['timestamp']
    .str.split(':', expand=True)
    .astype(int)
)

# Geohash -> Latitude Longitude
test_df['latitude'] = test_df['geohash'].apply(
    lambda x: pgh.decode(x)[0]
)

test_df['longitude'] = test_df['geohash'].apply(
    lambda x: pgh.decode(x)[1]
)

# Drop unused columns
drop_cols = ['timestamp', 'geohash']

if 'demand' in test_df.columns:
    drop_cols.append('demand')

test_df.drop(columns=drop_cols, inplace=True)

# =====================================================
# PREDICT
# =====================================================

print("Generating predictions...")

predictions = model.predict(test_df)

# =====================================================
# CREATE SUBMISSION
# =====================================================

submission = pd.DataFrame({
    'Index': submission_index,
    'demand': predictions
})

submission.to_csv(
    'submission.csv',
    index=False
)

print("\nSubmission file created!")
print(submission.head())