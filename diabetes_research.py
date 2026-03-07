import pandas as pd

url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"

columns = ["Pregnancies","Glucose","BloodPressure","SkinThickness",
           "Insulin","BMI","DiabetesPedigreeFunction","Age","Outcome"]

df = pd.read_csv(url, names=columns)

# print(df.head())
# print(df["Glucose"].min())
#print((df["Glucose"] == 0).sum())
# for col in ["BloodPressure","BMI","SkinThickness","Insulin"]:
#     print(col, (df[col] == 0).sum())
df = df.drop("Insulin", axis=1)
#print(df.columns)
cols = ["Glucose","BloodPressure","SkinThickness","BMI"]

df[cols] = df[cols].replace(0, float("nan"))
#print(df.isnull().sum())
df_baseline = df.dropna()
#print(df_baseline.shape)

# =========================
# Experiment 1: Baseline
# =========================
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

X = df_baseline.drop("Outcome", axis=1)
y = df_baseline["Outcome"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

pred = model.predict(X_test)

print("Baseline Accuracy:", accuracy_score(y_test, pred))

# =========================
# Experiment 2: Mean Imputation
# =========================

df_mean = df.copy()

for col in ["Glucose","BloodPressure","SkinThickness","BMI"]:
    df_mean[col] = df_mean[col].fillna(df_mean[col].mean())

print(df_mean.isnull().sum())


# =========================
# Train Model on Mean Imputed Data
# =========================

X = df_mean.drop("Outcome", axis=1)
y = df_mean["Outcome"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

pred = model.predict(X_test)

print("Mean Imputation Accuracy:", accuracy_score(y_test, pred))

# =========================
# Experiment 3: Median Imputation
# =========================

df_median = df.copy()

for col in ["Glucose","BloodPressure","SkinThickness","BMI"]:
    df_median[col] = df_median[col].fillna(df_median[col].median())

print(df_median.isnull().sum())

# =========================
# Train Model on Median Data
# =========================

X = df_median.drop("Outcome", axis=1)
y = df_median["Outcome"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

pred = model.predict(X_test)

print("Median Imputation Accuracy:", accuracy_score(y_test, pred))


# =========================
# Experiment 4: Normalization
# =========================

from sklearn.preprocessing import StandardScaler

df_norm = df_mean.copy()

X = df_norm.drop("Outcome", axis=1)
y = df_norm["Outcome"]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

pred = model.predict(X_test)

print("Normalization Accuracy:", accuracy_score(y_test, pred))


from sklearn.metrics import confusion_matrix, classification_report

print(confusion_matrix(y_test, pred))
print(classification_report(y_test, pred))