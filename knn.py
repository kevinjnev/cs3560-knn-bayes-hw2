#-------------------------------------------------------------------------
# AUTHOR: Kevin Nevarez
# FILENAME: knn.py
# SPECIFICATION: Trains a knn model on the email classification data and tests
#               its accuracy with a test set, predicting whether an email is spam or ham.
# FOR: CS 4210- Assignment #2
# TIME SPENT: 1 hr
#-----------------------------------------------------------*/

#IMPORTANT NOTE: YOU ARE ALLOWED TO USE ANY PYTHON LIBRARY TO COMPLETE THIS PROGRAM

#Importing some Python libraries
from sklearn.neighbors import KNeighborsClassifier
import pandas as pd

#Reading the data in a csv file using pandas
db = []
df = pd.read_csv('email_classification.csv')

class_map = {'ham': 1, 'spam': 2}
df.iloc[:, -1] = df.iloc[:, -1].map(class_map)


for _, row in df.iterrows():
    db.append(row.tolist())

num_of_predictions = 0
correct_predictions = 0


#Loop your data to allow each instance to be your test set
for i in range(len(db)):

    #Add the training features to the 20D array X removing the instance that will be used for testing in this iteration.
    #For instance, X = [[1, 2, 3, 4, 5, ..., 20]].
    #Convert each feature value to float to avoid warning messages
    #--> add your Python code here
    training_df = df.drop(i)
    
    X = []
    X = training_df.iloc[:, :-1].astype('float64').values


    #Transform the original training classes to numbers and add them to the vector Y.
    #Do not forget to remove the instance that will be used for testing in this iteration.
    #For instance, Y = [1, 2, ,...].
    #Convert each feature value to float to avoid warning messages
    #--> add your Python code here

    Y = training_df.iloc[:, -1].astype('float64').values

    #Store the test sample of this iteration in the vector testSample
    #--> add your Python code here

    testSample = df.iloc[i, :-1].astype('float64').values
    testClass = df.iloc[i, -1]

    #Fitting the knn to the data using k = 1 and Euclidean distance (L2 norm)
    #--> add your Python code here

    clf = KNeighborsClassifier(n_neighbors=1, p=2)
    clf = clf.fit(X, Y)

    #Use your test sample in this iteration to make the class prediction. For instance:
    #class_predicted = clf.predict([[1, 2, 3, 4, 5, ..., 20]])[0]
    #--> add your Python code here
    class_predicted = clf.predict([testSample])[0]
    num_of_predictions += 1

    #Compare the prediction with the true label of the test instance to start calculating the error rate.
    #--> add your Python code here
    if (class_predicted == testClass):
        correct_predictions += 1
    else:
        continue

#Print the error rate
#--> add your Python code here
error_rate = 1 - (correct_predictions / num_of_predictions)
print("error rate: " + str(error_rate))
