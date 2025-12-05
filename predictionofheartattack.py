# Import libraries
import pandas as pd
from sklearn.preprocessing import StandardScaler

# Load dataset
df = pd.read_csv('Dataset of Heart.csv')
print(df.head())
# Encode categorical variables
df['sex'] = df['sex'].map({'Male': 1, 'Female': 0})
df['cp'] = df['cp'].map({'Asymptomatic': 0, 'Atypical Angina': 1, 'Typical Angina': 2, 'Non-Angina': 3})
df['rest_ecg'] = df['rest_ecg'].map({'Normal': 0, 'ST Elevation': 1})
df['exng'] = df['exng'].map({'No': 0, 'Yes': 1})
df['slope'] = df['slope'].map({'Up Sloping': 0, 'Flat': 1})

# Check for missing values
print(df.isna().sum())

# Fill missing categorical values with mode
df['rest_ecg'].fillna(df['rest_ecg'].mode()[0], inplace=True)
df['slope'].fillna(df['slope'].mode()[0], inplace=True)

# Verify missing values
print(df.isna().sum())

# Scale numeric features
numeric_features = ['age', 'trtbps', 'chol', 'thalachh', 'oldpeak']
scaler = StandardScaler()
df[numeric_features] = scaler.fit_transform(df[numeric_features])

# Train-test split

from sklearn.model_selection import train_test_split

X = df.drop('target', axis=1)
y = df['target']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

print("X_train shape:", X_train.shape)
print("X_test shape:", X_test.shape)

#Exploratory Data Analysis (EDA)
import seaborn as sns
import matplotlib.pyplot as plt
pd.set_option('display.max_rows', None)
pd.set_option('display.max_columns', None)


# Summary statistics
print(df.describe())

# Correlation matrix
plt.figure(figsize=(12,8))
sns.heatmap(df.corr(), annot=True, cmap='coolwarm')
plt.title("Correlation Matrix")
plt.show()

# Bar chart for chest pain vs target
sns.countplot(x='cp', hue='target', data=df)
plt.title("Chest Pain Type vs Heart Disease")
plt.show()

# Logistic Regression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix

lr = LogisticRegression(max_iter=1000)
lr.fit(X_train, y_train)
y_pred_lr = lr.predict(X_test)

print("Logistic Regression Report:\n", classification_report(y_test, y_pred_lr))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred_lr))

# Decision Tree Classifier
from sklearn.tree import DecisionTreeClassifier

dt = DecisionTreeClassifier(random_state=42)
dt.fit(X_train, y_train)
y_pred_dt = dt.predict(X_test)

print("Decision Tree Report:\n", classification_report(y_test, y_pred_dt))

from sklearn import tree
plt.figure(figsize=(15,10))
tree.plot_tree(dt, feature_names=X.columns, class_names=['No Disease','Disease'], filled=True)
plt.show()

# Feature importance
importance = dt.feature_importances_
for i, col in enumerate(X.columns):
    print(f'{col}: {importance[i]:.2f}')
    
# Support Vector Machine SVM
from sklearn.svm import SVC

svm = SVC(kernel='linear')
svm.fit(X_train, y_train)
y_pred_svm = svm.predict(X_test)

print("SVM Report:\n", classification_report(y_test, y_pred_svm))

