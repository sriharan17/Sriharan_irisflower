from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.datasets import load_iris  
import pandas as pd
iris = load_iris()
df = pd.DataFrame(iris.data, columns=iris.feature_names)
df['species'] = iris.target
x = df.drop('species', axis=1)

y = df['species']
x_train, x_test, y_train, y_test = train_test_split(x, y,
test_size=0.2, random_state=42)
model = RandomForestClassifier()
model.fit(x_train, y_train)
accuracy = model.score(x_test, y_test)
print(f'Accuracy: {accuracy:.2f}')

