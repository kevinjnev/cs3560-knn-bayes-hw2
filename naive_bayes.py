#-------------------------------------------------------------------------
# AUTHOR: Kevin Nevarez
# FILENAME: naive_bayes.py
# SPECIFICATION: Uses naive bayes to predict whether someone should play tennis based on the weather
# FOR: CS 4210- Assignment #2
# TIME SPENT: 1 hr
#-----------------------------------------------------------*/

#IMPORTANT NOTE: YOU ARE ALLOWED TO USE ANY PYTHON LIBRARY TO COMPLETE THIS PROGRAM

#Importing some Python libraries

from sklearn.naive_bayes import GaussianNB
import pandas as pd
import numpy as np

db_training = []
db_test = []

#Reading the training data using Pandas

df = pd.read_csv('weather_training.csv')
for _, row in df.iterrows():
    db_training.append(row.tolist())

#Transform the original training features to numbers and add them to the 4D array X.
#For instance Sunny = 1, Overcast = 2, Rain = 3, X = [[3, 1, 1, 2], [1, 3, 2, 2], ...]]
#--> add your Python code here

outlook_map = {'Sunny': 1, 'Overcast': 2, 'Rain': 3}
temperature_map = {'Hot': 1, 'Mild': 2, 'Cool': 3}
humidity_map = {'High': 1, 'Normal': 2}
wind_map = {'Strong': 1, 'Weak': 2}
class_map = {'Yes': 1, 'No': 2}

X = []
for row in db_training:
    row_in_x = [outlook_map[row[1]], temperature_map[row[2]], humidity_map[row[3]], wind_map[row[4]]]
    X.append(row_in_x)

#Transform the original training classes to numbers and add them to the vector Y.
#For instance Yes = 1, No = 2, so Y = [1, 1, 2, 2, ...]

Y = []
for row in db_training:
    Y.append(class_map[row[5]])

#Fitting the naive bayes to the data using smoothing
#--> add your Python code here

clf = GaussianNB()
clf = clf.fit(X, Y)

#Reading the test data using Pandas

df = pd.read_csv('weather_test.csv')
for _, row in df.iterrows():
    db_test.append(row)
    
#Printing the header of the solution
#--> add your Python code here
print(f"{'Day':<12} {'Outlook':<12} {'Temperature':<12} {'Humidity':<12} {'Wind':<12} {'PlayTennis':<12} {'Confidence':<12}")

#Use your test samples to make probabilistic predictions. For instance: clf.predict_proba([[3, 1, 2, 1]])[0]
#--> add your Python code here

for row in db_test:
    row_attributes = [outlook_map[row.iloc[1]], temperature_map[row.iloc[2]], humidity_map[row.iloc[3]], wind_map[row.iloc[4]]]
    predictions = clf.predict_proba([row_attributes])[0]
    
    max_confidence = max(predictions)
    
    if (max_confidence >= 0.75):
        predicted_class = np.argmax(predictions) + 1 #have to add 1 because of how I mapped it
        if predicted_class == 1:
            print(f"{row.iloc[0]:<12} {row.iloc[1]:<12} {row.iloc[2]:<12} {row.iloc[3]:<12} {row.iloc[4]:<12} {'Yes':<12} {max_confidence:.2f}")
        else:
            print(f"{row.iloc[0]:<12} {row.iloc[1]:<12} {row.iloc[2]:<12} {row.iloc[3]:<12} {row.iloc[4]:<12} {'No':<12} {max_confidence:.2f}")
