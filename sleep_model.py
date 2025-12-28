import pandas as pd
from sklearn.ensemble import RandomForestRegressor

# -----------------------------
# Mapping categorical values
# -----------------------------
mapping = {
    "low": 0,
    "moderate": 1,
    "high": 2
}

# -----------------------------
# Create training data
# -----------------------------
data = [
    {"age": 15, "activity": "high", "energy": "moderate", "anxiety": "low", "brain": "high", "sleep": 9},
    {"age": 16, "activity": "low", "energy": "low", "anxiety": "high", "brain": "low", "sleep": 9.5},
    {"age": 14, "activity": "moderate", "energy": "moderate", "anxiety": "moderate", "brain": "moderate", "sleep": 9.25},
    {"age": 18, "activity": "high", "energy": "high", "anxiety": "low", "brain": "high", "sleep": 7.5},
    {"age": 12, "activity": "low", "energy": "low", "anxiety": "high", "brain": "low", "sleep": 11},
    {"age": 13, "activity": "moderate", "energy": "moderate", "anxiety": "moderate", "brain": "moderate", "sleep": 9.25},
    {"age": 15, "activity": "high", "energy": "low", "anxiety": "high", "brain": "moderate", "sleep": 10.5},
]

df = pd.DataFrame(data)

# Convert categories to numbers
for col in ["activity", "energy", "anxiety", "brain"]:
    df[col] = df[col].map(mapping)

X = df[["age", "activity", "energy", "anxiety", "brain"]]
y = df["sleep"]

# -----------------------------
# Train model
# -----------------------------
rf = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

rf.fit(X, y)
