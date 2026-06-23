import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report

dataset=pd.read_csv('Dataset/archive/Iris.csv')

"""
print("Head\n")
print(dataset.head())

print("Tail\n")
print(dataset.tail())

print("Shape\n")
print(dataset.shape)

print("Info\n")
print(dataset.info())

print("Describe\n")
print(dataset.describe()) 
"""

y=dataset['Species']
X=dataset.drop(['Id','Species'],axis=1)

X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=32)

scaler=StandardScaler()
X_train_scaled=scaler.fit_transform(X_train)
X_test_scaled=scaler.transform(X_test)

model=KNeighborsClassifier(n_neighbors=5)

model.fit(X_train_scaled,y_train)

y_pred=model.predict(X_test_scaled)

accuracy=accuracy_score(y_test,y_pred)
print("Accuracy:", accuracy)

cm=confusion_matrix(y_test,y_pred)
print(cm)

print(classification_report(y_test,y_pred))

