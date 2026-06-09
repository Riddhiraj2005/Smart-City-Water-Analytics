import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import accuracy_score
from sklearn.metrics import r2_score

df = pd.read_csv("data/water_data.csv")

state_encoder = LabelEncoder()
district_encoder = LabelEncoder()
area_encoder = LabelEncoder()
material_encoder = LabelEncoder()

df["state"] = state_encoder.fit_transform(df["state"])
df["district"] = district_encoder.fit_transform(df["district"])
df["area"] = area_encoder.fit_transform(df["area"])
df["pipe_material"] = material_encoder.fit_transform(df["pipe_material"])

features = [
    "state",
    "district",
    "area",
    "flow_rate_lpm",
    "pressure_bar",
    "temperature",
    "humidity",
    "pipe_age_years",
    "pipe_material",
    "population",
    "day_of_week",
    "hour"
]

X = df[features]

# Consumption Model

y1 = df["water_consumption_liters"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y1,
    test_size=0.2,
    random_state=42
)

consumption_model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

consumption_model.fit(X_train, y_train)

predictions = consumption_model.predict(X_test)

print("Consumption Model")
print("MAE:", mean_absolute_error(y_test, predictions))
print("R2:", r2_score(y_test, predictions))

# Leakage Model

y2 = df["leak_status"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y2,
    test_size=0.2,
    random_state=42
)

leakage_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

leakage_model.fit(X_train, y_train)

predictions = leakage_model.predict(X_test)

print("\nLeakage Model")
print("Accuracy:", accuracy_score(y_test, predictions))

joblib.dump(
    consumption_model,
    "models/consumption_model.pkl"
)

joblib.dump(
    leakage_model,
    "models/leakage_model.pkl"
)

joblib.dump(state_encoder, "models/state_encoder.pkl")
joblib.dump(district_encoder, "models/district_encoder.pkl")
joblib.dump(area_encoder, "models/area_encoder.pkl")

joblib.dump(
    material_encoder,
    "models/material_encoder.pkl"
)

print("\nModels Saved")