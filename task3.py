import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, classification_report
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv("bank-full.csv", sep=";")

# Show first 5 rows
print("First 5 Rows:")
print(df.head())

# Show dataset info
print("\nDataset Information:")
print(df.info())

# Convert all categorical columns into numeric columns
df = pd.get_dummies(df, drop_first=True)

# Target column (y_yes will be created automatically)
X = df.drop("y_yes", axis=1)
y = df["y_yes"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Create model
model = DecisionTreeClassifier(random_state=42, max_depth=5)

# Train model
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Accuracy
print("\nAccuracy:", accuracy_score(y_test, y_pred))

# Classification report
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Plot decision tree
plt.figure(figsize=(20,10))
plot_tree(
    model,
    feature_names=X.columns,
    class_names=["No", "Yes"],
    filled=True,
    rounded=True,
    fontsize=8
)

plt.title("Decision Tree Classifier")
plt.savefig("decision_tree.png")
plt.show()