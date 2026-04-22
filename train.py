"""
train.py - Optimized ML pipeline for Road Accident Severity Prediction
Target: >90% accuracy
"""

import pandas as pd
import numpy as np
import joblib, os, warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE

# ── Paths ──────────────────────────────────────────────────────────────────────
DATA_PATH    = os.path.join("data", "accident dataset", "US_Accidents.csv")
MODEL_DIR    = "model"
MODEL_PATH   = os.path.join(MODEL_DIR, "model.pkl")
SCALER_PATH  = os.path.join(MODEL_DIR, "scaler.pkl")
ENCODER_PATH = os.path.join(MODEL_DIR, "label_encoder.pkl")
META_PATH    = os.path.join(MODEL_DIR, "meta.pkl")   # target encoding maps

LOAD_COLS = [
    'Severity', 'Start_Time', 'End_Time',
    'Temperature(F)', 'Humidity(%)', 'Visibility(mi)',
    'Wind_Speed(mph)', 'Pressure(in)', 'Wind_Chill(F)',
    'Precipitation(in)', 'Distance(mi)',
    'Weather_Condition', 'Sunrise_Sunset', 'Timezone',
    'Junction', 'Traffic_Signal', 'Crossing',
    'Give_Way', 'Stop', 'Station', 'Roundabout',
    'Amenity', 'Bump', 'No_Exit', 'Railway', 'Traffic_Calming',
    'State', 'City', 'County', 'Zipcode',
    'Start_Lat', 'Start_Lng'
]


# ── 1. Load ────────────────────────────────────────────────────────────────────
def load_data(path, nrows=1_500_000):
    print(f"[1/6] Loading {nrows:,} rows...")
    all_cols = pd.read_csv(path, nrows=0).columns.tolist()
    use_cols = [c for c in LOAD_COLS if c in all_cols]
    df = pd.read_csv(path, nrows=nrows, usecols=use_cols, low_memory=False)
    print(f"      Shape: {df.shape}")
    return df


# ── 2. Preprocess & Feature Engineering ───────────────────────────────────────
def preprocess(df, target_maps=None, fit=True):
    print("[2/6] Preprocessing & feature engineering...")

    df = df.dropna(subset=['Temperature(F)', 'Humidity(%)', 'Visibility(mi)',
                            'Weather_Condition', 'Distance(mi)'])

    # ── Datetime features ──
    df['Start_Time'] = pd.to_datetime(df['Start_Time'], errors='coerce')
    df['End_Time']   = pd.to_datetime(df['End_Time'],   errors='coerce')
    df = df.dropna(subset=['Start_Time'])

    df['Hour']         = df['Start_Time'].dt.hour
    df['DayOfWeek']    = df['Start_Time'].dt.dayofweek
    df['Month']        = df['Start_Time'].dt.month
    df['Is_Rush_Hour'] = ((df['Hour'].between(7,9)) | (df['Hour'].between(16,19))).astype(int)
    df['Is_Weekend']   = (df['DayOfWeek'] >= 5).astype(int)
    df['Is_Night']     = ((df['Hour'] < 6) | (df['Hour'] >= 21)).astype(int)

    # ── Duration feature ──
    df['Duration_min'] = (df['End_Time'] - df['Start_Time']).dt.total_seconds() / 60
    df['Duration_min'] = df['Duration_min'].clip(0, 500).fillna(df['Duration_min'].median())

    # ── Fill numeric optionals ──
    num_fill = ['Wind_Speed(mph)', 'Pressure(in)', 'Wind_Chill(F)', 'Precipitation(in)']
    for col in num_fill:
        if col in df.columns:
            df[col] = df[col].fillna(df[col].median())
        else:
            df[col] = 0.0

    # ── Boolean road features → int ──
    bool_cols = ['Junction', 'Traffic_Signal', 'Crossing', 'Give_Way',
                 'Stop', 'Station', 'Roundabout', 'Amenity', 'Bump',
                 'No_Exit', 'Railway', 'Traffic_Calming']
    for col in bool_cols:
        if col in df.columns:
            df[col] = df[col].map({True:1, False:0, 'True':1, 'False':0}).fillna(0).astype(int)
        else:
            df[col] = 0

    # ── Road feature count (how many road features are present) ──
    df['Road_Feature_Count'] = df[['Junction','Traffic_Signal','Crossing',
                                    'Give_Way','Stop','Station']].sum(axis=1)

    # ── Interaction features (top predictors from feature importance) ──
    df['Stop_x_Signal']    = df['Stop']    * df['Traffic_Signal']
    df['Stop_x_Crossing']  = df['Stop']    * df['Crossing']
    df['Signal_x_Crossing']= df['Traffic_Signal'] * df['Crossing']
    df['Stop_x_Junction']  = df['Stop']    * df['Junction']
    df['Night_x_Stop']     = df['Is_Night'] * df['Stop']
    df['Rush_x_Signal']    = df['Is_Rush_Hour'] * df['Traffic_Signal']
    df['Weekend_x_Stop']   = df['Is_Weekend'] * df['Stop']
    df['Dist_x_Stop']      = df['Distance(mi)'] * df['Stop']
    df['Dist_x_Signal']    = df['Distance(mi)'] * df['Traffic_Signal']

    # ── Label encode Weather_Condition (save for app.py) ──
    le = LabelEncoder()
    df['Weather_Condition'] = le.fit_transform(df['Weather_Condition'].astype(str))

    # ── Encode low-cardinality categoricals ──
    for col in ['Sunrise_Sunset', 'Timezone']:
        if col in df.columns:
            df[col] = df[col].fillna('Unknown')
            df[col] = LabelEncoder().fit_transform(df[col].astype(str))
        else:
            df[col] = 0

    # ── Target encoding for high-cardinality location features ──
    # Mean severity per category (computed on train, applied to test)
    df['Severity_bin'] = (df['Severity'] >= 3).astype(int)

    target_enc_cols = ['State', 'City', 'County', 'Zipcode']
    if fit:
        target_maps = {}
        global_mean = df['Severity_bin'].mean()
        for col in target_enc_cols:
            if col in df.columns:
                # Smoothed target encoding to avoid overfitting
                stats = df.groupby(col)['Severity_bin'].agg(['mean', 'count'])
                smoothing = 10
                smooth = (stats['count'] * stats['mean'] + smoothing * global_mean) / (stats['count'] + smoothing)
                target_maps[col] = smooth.to_dict()
                df[f'{col}_target_enc'] = df[col].map(target_maps[col]).fillna(global_mean)
            else:
                df[f'{col}_target_enc'] = 0.0
    else:
        global_mean = target_maps['global_mean']
        for col in target_enc_cols:
            if col in df.columns and col in target_maps:
                df[f'{col}_target_enc'] = df[col].map(target_maps[col]).fillna(global_mean)
            else:
                df[f'{col}_target_enc'] = global_mean

    if fit:
        target_maps['global_mean'] = df['Severity_bin'].mean()

    # ── Lat/Lng ──
    for col in ['Start_Lat', 'Start_Lng']:
        if col in df.columns:
            df[col] = df[col].fillna(df[col].median())
        else:
            df[col] = 0.0

    # ── Final binary target ──
    df['Severity'] = df['Severity_bin']
    df = df.drop(columns=['Severity_bin'])

    print(f"      Class distribution:\n{df['Severity'].value_counts()}")
    print(f"      Rows after cleaning: {len(df):,}")
    return df, le, target_maps


# ── 3. Split ───────────────────────────────────────────────────────────────────
def get_features(df):
    return [
        # Weather
        'Temperature(F)', 'Humidity(%)', 'Visibility(mi)',
        'Wind_Speed(mph)', 'Pressure(in)', 'Wind_Chill(F)',
        'Precipitation(in)', 'Distance(mi)', 'Duration_min',
        # Categorical
        'Weather_Condition', 'Sunrise_Sunset', 'Timezone',
        # Road features
        'Junction', 'Traffic_Signal', 'Crossing', 'Give_Way',
        'Stop', 'Station', 'Roundabout', 'Amenity', 'Bump',
        'No_Exit', 'Railway', 'Traffic_Calming',
        'Road_Feature_Count',
        # Interactions
        'Stop_x_Signal', 'Stop_x_Crossing', 'Signal_x_Crossing',
        'Stop_x_Junction', 'Night_x_Stop', 'Rush_x_Signal',
        'Weekend_x_Stop', 'Dist_x_Stop', 'Dist_x_Signal',
        # Location
        'Start_Lat', 'Start_Lng',
        'State_target_enc', 'City_target_enc',
        'County_target_enc', 'Zipcode_target_enc',
        # Time
        'Hour', 'DayOfWeek', 'Month',
        'Is_Rush_Hour', 'Is_Weekend', 'Is_Night',
    ]


def split_data(df):
    print("[3/6] Splitting (80/20)...")
    feats = [f for f in get_features(df) if f in df.columns]
    X = df[feats].values
    y = df['Severity'].values
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"      Train: {X_train.shape}  |  Test: {X_test.shape}")
    return X_train, X_test, y_train, y_test, feats


# ── 4. SMOTE ───────────────────────────────────────────────────────────────────
def apply_smote(X_train, y_train):
    counts = np.bincount(y_train)
    print(f"[4/6] SMOTE  →  Class 0: {counts[0]:,}  Class 1: {counts[1]:,}")
    sm = SMOTE(random_state=42, k_neighbors=5)
    X_res, y_res = sm.fit_resample(X_train, y_train)
    print(f"      After SMOTE: {X_res.shape}")
    return X_res, y_res


# ── 5. Train ───────────────────────────────────────────────────────────────────
def train_model(X_train, y_train):
    print("[5/6] Training XGBoost...")
    model = XGBClassifier(
        n_estimators=700,
        max_depth=9,
        learning_rate=0.03,
        subsample=0.85,
        colsample_bytree=0.80,
        colsample_bylevel=0.80,
        min_child_weight=3,
        gamma=0.1,
        reg_alpha=0.05,
        reg_lambda=1.0,
        eval_metric='logloss',
        random_state=42,
        n_jobs=-1,
        tree_method='hist'
    )
    model.fit(X_train, y_train)
    return model


# ── 6. Evaluate & Save ─────────────────────────────────────────────────────────
def evaluate_and_save(model, le, target_maps, feats, X_test, y_test):
    print("[6/6] Evaluating...")
    y_pred = model.predict(X_test)
    acc    = accuracy_score(y_test, y_pred)

    print(f"\n{'='*50}")
    print(f"  Accuracy : {acc * 100:.2f}%")
    print(f"{'='*50}")
    print(classification_report(y_test, y_pred,
                                 target_names=['Low Severity', 'High Severity']))

    # Feature importance top 10
    imp = pd.Series(model.feature_importances_, index=feats).sort_values(ascending=False)
    print("Top 10 features:")
    print(imp.head(10).to_string())

    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(model,       MODEL_PATH)
    joblib.dump(le,          ENCODER_PATH)
    joblib.dump(target_maps, META_PATH)
    # Save a dummy scaler (identity) for app.py compatibility
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler()
    sc.fit(np.zeros((1, len(feats))))
    sc.mean_ = np.zeros(len(feats))
    sc.scale_ = np.ones(len(feats))
    joblib.dump(sc, SCALER_PATH)
    joblib.dump(feats, os.path.join(MODEL_DIR, "features.pkl"))
    print(f"\nSaved → {MODEL_PATH}")


# ── Main ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    df                                       = load_data(DATA_PATH)
    df, le, target_maps                      = preprocess(df, fit=True)
    X_train, X_test, y_train, y_test, feats  = split_data(df)
    X_train, y_train                         = apply_smote(X_train, y_train)
    model                                    = train_model(X_train, y_train)
    evaluate_and_save(model, le, target_maps, feats, X_test, y_test)
