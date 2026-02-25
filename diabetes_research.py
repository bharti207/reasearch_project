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

