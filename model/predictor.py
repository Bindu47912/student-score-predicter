import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("data/StudentsPerformance.csv")

print("Shape:", df.shape)

df_encoded = pd.get_dummies(df, columns=["gender", "race/ethnicity", "parental level of education", "lunch", "test preparation course"])

X = df_encoded.drop(columns=["math score"])
y = df_encoded["math score"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("\nModel Results:")
print(f"  MAE  : {mean_absolute_error(y_test, y_pred):.2f}")
print(f"  R²   : {r2_score(y_test, y_pred):.2f}")

plt.figure(figsize=(7, 5))
plt.scatter(y_test, y_pred, color="steelblue", edgecolors="white", linewidth=0.5)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], "r--", linewidth=1)
plt.xlabel("Actual math score")
plt.ylabel("Predicted math score")
plt.title("Actual vs Predicted math scores")
plt.tight_layout()
plt.savefig("actual_vs_predicted.png")
plt.show()

plt.figure(figsize=(7, 4))
sns.histplot(df["math score"], bins=15, kde=True, color="steelblue")
plt.xlabel("Math score")
plt.title("Math score distribution")
plt.tight_layout()
plt.savefig("score_distribution.png")
plt.show()

feature_names = X.columns.tolist()
coefficients = model.coef_
coef_df = pd.DataFrame({"feature": feature_names, "coefficient": coefficients})
coef_df = coef_df.reindex(coef_df["coefficient"].abs().sort_values(ascending=False).index)

plt.figure(figsize=(9, 5))
sns.barplot(data=coef_df.head(10), x="coefficient", y="feature", color="steelblue")
plt.title("Top 10 features influencing math score")
plt.tight_layout()
plt.savefig("feature_importance.png")
plt.show()