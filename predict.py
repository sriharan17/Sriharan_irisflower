from pyexpat import model
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
# Load the iris dataset
from sklearn.datasets import load_iris
iris = load_iris()
# Create a DataFrame from the iris dataset
df = pd.DataFrame(iris.data, columns=iris.feature_names)
df['species'] = iris.target
# Prepare the features and target variable
X = df.drop('species', axis=1)
y = df['species']
# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
# Train the Random Forest Classifier
model = RandomForestClassifier()
model.fit(X_train, y_train)


prediction = model.predict(X_test)
flower_names = iris.target_names
predicted_flower_names = [flower_names[pred] for pred in prediction]

print(predicted_flower_names[3])   
