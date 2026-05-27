import pandas as pd
import joblib

from sklearn.model_selection import (
    train_test_split,
    GridSearchCV
)

from sklearn.preprocessing import LabelEncoder

from sklearn.tree import DecisionTreeRegressor

from sklearn.metrics import (
    r2_score,
    mean_absolute_error,
    mean_squared_error
)

# =====================================
# LOAD DATA
# =====================================

df = pd.read_csv("data/car_data.csv")

print("Dataset Shape:", df.shape)

# =====================================
# REMOVE DUPLICATES
# =====================================

df.drop_duplicates(inplace=True)

# =====================================
# FEATURE ENGINEERING
# =====================================

CURRENT_YEAR = 2025

df["Car_Age"] = CURRENT_YEAR - df["year"]

# Remove columns not needed
df.drop(
    ["year", "name"],
    axis=1,
    inplace=True
)

# =====================================
# ENCODE CATEGORICAL COLUMNS
# =====================================

categorical_cols = [
    "fuel",
    "seller_type",
    "transmission",
    "owner"
]

encoders = {}

for col in categorical_cols:

    encoder = LabelEncoder()

    df[col] = encoder.fit_transform(
        df[col].astype(str)
    )

    encoders[col] = encoder

# =====================================
# SAVE CLEANED DATA
# =====================================

df.to_csv(
    "data/cleaned_car_data.csv",
    index=False
)

# =====================================
# FEATURES & TARGET
# =====================================

X = df.drop(
    "selling_price",
    axis=1
)

y = df["selling_price"]

print("\nFeatures Used:")
print(X.columns.tolist())

# =====================================
# TRAIN TEST SPLIT
# =====================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

# =====================================
# HYPERPARAMETER TUNING
# =====================================

param_grid = {

    "max_depth": [
        3,
        5,
        7,
        10,
        15,
        None
    ],

    "min_samples_split": [
        2,
        5,
        10
    ],

    "min_samples_leaf": [
        1,
        2,
        4
    ]
}

grid_search = GridSearchCV(
    estimator=DecisionTreeRegressor(
        random_state=42
    ),
    param_grid=param_grid,
    cv=5,
    scoring="r2",
    n_jobs=-1
)

grid_search.fit(
    X_train,
    y_train
)

model = grid_search.best_estimator_

# =====================================
# BEST PARAMETERS
# =====================================

print("\nBest Parameters:")
print(grid_search.best_params_)

# =====================================
# PREDICTIONS
# =====================================

predictions = model.predict(
    X_test
)

# =====================================
# EVALUATION
# =====================================

r2 = r2_score(
    y_test,
    predictions
)

mae = mean_absolute_error(
    y_test,
    predictions
)

rmse = mean_squared_error(
    y_test,
    predictions
) ** 0.5

print("\nR2 Score:", r2)
print("MAE:", mae)
print("RMSE:", rmse)

# =====================================
# SAVE MODEL FILES
# =====================================

joblib.dump(
    model,
    "models/decision_tree_model.pkl"
)

joblib.dump(
    encoders,
    "models/label_encoders.pkl"
)

print("\nFiles Saved Successfully")
print("models/decision_tree_model.pkl")
print("models/label_encoders.pkl")