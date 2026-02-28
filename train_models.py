import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
import joblib

# Load dataset
df = pd.read_excel("aegis_harvest_dataset.xlsx")

# ---------------- REGRESSION ----------------
features = ['Temp_C','Humidity_Pct','Vibration_G','Distance_KM']
target = 'Days_Left'

X = df[features]
y = df[target]

reg = RandomForestRegressor(n_estimators=200, random_state=42)
reg.fit(X,y)

joblib.dump(reg,"shelf_life_model.pkl")

# ---------------- CLASSIFIER ----------------
Xc = df.drop(columns=["Best_Center"])
yc = df["Best_Center"]

Xc = pd.get_dummies(Xc)

clf = RandomForestClassifier(n_estimators=200, random_state=42)
clf.fit(Xc,yc)

joblib.dump(clf,"center_classifier.pkl")
joblib.dump(Xc.columns,"classifier_cols.pkl")

print("Models trained")