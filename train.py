from sklearn import svm
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import StandardScaler
import joblib
import os

from preprocess import load_data

# Load dataset
data_dir = "data/train"
X, y = load_data(data_dir)

print("Total samples:", len(X))

if len(X) == 0:
    print("No data found! Check your dataset path.")
    exit()

# Scaling
scaler = StandardScaler()
X = scaler.fit_transform(X)

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Model
model = svm.SVC(kernel='rbf', C=1)

print("Training model... ⏳")
model.fit(X_train, y_train)

# Evaluation
y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# Save model
os.makedirs("models", exist_ok=True)
joblib.dump((model, scaler), "models/svm_model.pkl")

print("Model saved in models/svm_model.pkl ✅")