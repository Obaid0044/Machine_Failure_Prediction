import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.tree import plot_tree
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Load the dataset
data = pd.read_csv("dataset/ai4i2020.csv")

# Display first five rows
print(data.head())
# Display dataset information
print("\nDataset Information:")
data.info()

# Check dataset shape
print("\nDataset Shape:")
print(data.shape)

# Check missing values
print("\nMissing Values:")
print(data.isnull().sum())
# Display all column names
print("\nColumn Names:")
print(data.columns.tolist())

# Check machine failure distribution
print("\nMachine Failure Distribution:")
print(data["Machine failure"].value_counts())

# Check percentage distribution
print("\nMachine Failure Percentage:")
print(data["Machine failure"].value_counts(normalize=True) * 100)
# Statistical summary of numerical columns
print("\nStatistical Summary:")
print(data.describe())
# Check product type distribution
print("\nProduct Type Distribution:")
print(data["Type"].value_counts())
# Check duplicate records
print("\nDuplicate Records:")
print(data.duplicated().sum())
# Identify target and input features

target = "Machine failure"

drop_columns = [
    "UDI",
    "Product ID",
    "TWF",
    "HDF",
    "PWF",
    "OSF",
    "RNF"
]

X = data.drop(columns=drop_columns + [target])
y = data[target]

print("\nInput Features:")
print(X.columns.tolist())

print("\nTarget Variable:")
print(y.name)

print("\nInput Shape:", X.shape)
print("Target Shape:", y.shape)
# Encode categorical feature
X = pd.get_dummies(X, columns=["Type"], dtype=int)

print("\nEncoded Input Features:")
print(X.head())

print("\nEncoded Data Shape:")
print(X.shape)
# Split dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

print("\nTraining Data Shape:", X_train.shape)
print("Testing Data Shape:", X_test.shape)

print("\nTraining Target Shape:", y_train.shape)
print("Testing Target Shape:", y_test.shape)
# Create Decision Tree model
model = DecisionTreeClassifier(
    max_depth=6,
    class_weight="balanced",
    random_state=42
)

# Train the model
model.fit(X_train, y_train)

print("\nDecision Tree Model Trained Successfully!")
# Make predictions on test data
y_pred = model.predict(X_test)

# Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\nModel Evaluation Results:")
print("Accuracy:", accuracy * 100, "%")

# Classification report
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Confusion matrix
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))
# Confusion Matrix Visualization
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6, 4))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["No Failure", "Failure"],
    yticklabels=["No Failure", "Failure"]
)

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.show()
# Feature Importance Visualization
importance = model.feature_importances_

feature_importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": importance
})

feature_importance = feature_importance.sort_values(
    by="Importance", ascending=False
)

print("\nFeature Importance:")
print(feature_importance)

plt.figure(figsize=(10, 6))
sns.barplot(
    data=feature_importance,
    x="Importance",
    y="Feature"
)

plt.title("Feature Importance")
plt.xlabel("Importance Score")
plt.ylabel("Machine Parameters")
plt.tight_layout()
plt.show()
# Decision Tree Visualization
plt.figure(figsize=(20, 10))

plot_tree(
    model,
    feature_names=X.columns,
    class_names=["No Failure", "Failure"],
    filled=True,
    rounded=True,
    fontsize=8
)

plt.title("Decision Tree Visualization")
plt.tight_layout()
plt.show()
# Prediction for a New Machine Sample

new_sample = pd.DataFrame([{
    "Air temperature [K]": 300,
    "Process temperature [K]": 310,
    "Rotational speed [rpm]": 1500,
    "Torque [Nm]": 40,
    "Tool wear [min]": 100,
    "Type_H": 0,
    "Type_L": 0,
    "Type_M": 1
}])

# Match the training feature order
new_sample = new_sample.reindex(columns=X.columns)

# Predict machine failure
prediction = model.predict(new_sample)

print("\nNew Machine Prediction:")

if prediction[0] == 1:
    print("Machine Failure Predicted!")
else:
    print("No Machine Failure Predicted.")
    # Save trained model
joblib.dump(model, "machine_failure_model.pkl")

# Save feature column names
joblib.dump(X.columns.tolist(), "feature_columns.pkl")

print("\nModel and feature columns saved successfully!")
