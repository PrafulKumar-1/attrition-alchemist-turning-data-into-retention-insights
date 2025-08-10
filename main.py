import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import matplotlib.pyplot as plt
import seaborn as sns

# Synthetic data generation
data = {
    'Age': np.random.randint(22, 60, 100),
    'Department': np.random.choice(['Sales', 'HR', 'Engineering', 'Marketing'], 100),
    'DistanceFromHome': np.random.randint(1, 30, 100),
    'Education': np.random.choice(['Bachelor', 'Master', 'PhD'], 100),
    'Gender': np.random.choice(['Male', 'Female'], 100),
    'JobSatisfaction': np.random.randint(1, 5, 100),
    'MonthlyIncome': np.random.randint(3000, 15000, 100),
    'NumCompaniesWorked': np.random.randint(0, 5, 100),
    'OverTime': np.random.choice(['Yes', 'No'], 100),
    'PerformanceRating': np.random.randint(3, 5, 100),
    'RelationshipSatisfaction': np.random.randint(1, 5, 100),
    'TotalWorkingYears': np.random.randint(1, 20, 100),
    'TrainingTimesLastYear': np.random.randint(0, 4, 100),
    'WorkLifeBalance': np.random.randint(1, 5, 100),
    'YearsAtCompany': np.random.randint(0, 10, 100),
    'Attrition': np.random.choice(['Yes', 'No'], 100, p=[0.2, 0.8])  # Simulate attrition rate
}

df = pd.DataFrame(data)

# Data Preprocessing
df['Gender'] = df['Gender'].map({'Male': 0, 'Female': 1})
df['OverTime'] = df['OverTime'].map({'Yes': 1, 'No': 0})
df['Attrition'] = df['Attrition'].map({'Yes': 1, 'No': 0})

df = pd.get_dummies(df, columns=['Department', 'Education'])

# Feature Selection
X = df.drop('Attrition', axis=1)
y = df['Attrition']

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Model Training
model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

# Model Evaluation
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy: {accuracy}")
print(classification_report(y_test, y_pred))

# Feature Importance Visualization
feature_importances = model.feature_importances_
feature_names = X.columns
feature_importance_df = pd.DataFrame({'Feature': feature_names, 'Importance': feature_importances})
feature_importance_df = feature_importance_df.sort_values('Importance', ascending=False)

plt.figure(figsize=(10, 6))
sns.barplot(x='Importance', y='Feature', data=feature_importance_df)
plt.title('Feature Importance')
plt.show()