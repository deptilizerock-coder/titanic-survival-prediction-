from sklearn.ensemble import RandomForestClassifier
import warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.preprocessing import StandardScaler
# Step 1: Load dataset
data = pd.read_csv("train.csv")

print("First five rows:")
print(data.head())

# Step 2: Select input and output
X = data[['Pclass', 'Sex', 'Age', 'SibSp',
          'Parch', 'Fare', 'Embarked']]

y = data['Survived']

# Step 3: Separate numerical and categorical columns
num_cols = ['Pclass', 'Age', 'SibSp', 'Parch', 'Fare']
cat_cols = ['Sex', 'Embarked']

# Step 4: Handle missing values and encode data
num_process = Pipeline([
    ('imputer', SimpleImputer(strategy='median'))
])
cat_process = Pipeline([
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', OneHotEncoder(handle_unknown='ignore'))
])

preprocessor = ColumnTransformer([
    ('num', num_process, num_cols),
    ('cat', cat_process, cat_cols)
])

# Step 5: Create ML model
model = Pipeline([
    ('preprocessing', preprocessor),
    ('classifier', RandomForestClassifier(
        n_estimators=500,
        max_depth=8,
        min_samples_split=4,
        min_samples_leaf=1,
        max_features='sqrt',
        random_state=42
        
    ))
])
# Step 6: Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Step 7: Train model
model.fit(X_train, y_train)

# Step 8: Make predictions
y_pred = model.predict(X_test)

# Step 9: Evaluate model
accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:", accuracy * 100, "%")
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Step 10: Predict a new passenger
new_passenger = pd.DataFrame([{
    'Pclass': 3,
    'Sex': 'male',
    'Age': 22,
    'SibSp': 1,
    'Parch': 0,
    'Fare': 7.25,
    'Embarked': 'S'
}])

prediction = model.predict(new_passenger)

if prediction[0] == 1:
    print("\nPassenger Survived!")
else:
    print("\nPassenger Did Not Survive!")
