#-------------------------------------------------------------------------
# AUTHOR: Kevin Nevarez
# FILENAME: decision_tree_2.py
# SPECIFICATION: Trains decision trees on three different training sets and
#               evaluates their accuracy with a test set, printing the average accuracy
#               for 10 runs with each training set.
# FOR: CS 4210- Assignment #2
# TIME SPENT: 1 hr
#-----------------------------------------------------------*/

#IMPORTANT NOTE: YOU ARE ALLOWED TO USE ANY PYTHON LIBRARY TO COMPLETE THIS PROGRAM

#Importing some Python libraries
from sklearn import tree
import pandas as pd
import numpy as np

dataSets = ['contact_lens_training_1.csv', 'contact_lens_training_2.csv', 'contact_lens_training_3.csv']

#Reading the test data in a csv file using pandas
df_test = pd.read_csv('contact_lens_test.csv')

for ds in dataSets:

    dbTraining = []
    X = []
    Y = []

    #Reading the training data in a csv file using pandas
    # --> add your Python code here
    dbTraining = []
    df_training = pd.read_csv(ds)
    for _, row in df_training.iterrows():
        dbTraining.append(row.tolist())

    

    #Transform the original categorical training features to numbers and add to the 4D array X.
    #For instance Young = 1, Prepresbyopic = 2, Presbyopic = 3, X = [[1, 1, 1, 1], [2, 2, 2, 2], ...]]
    #--> add your Python code here
    age_map = {'Young': 1, 'Presbyopic': 2, 'Prepresbyopic': 3}
    prescription_map = {'Myope': 1, 'Hypermetrope': 2}
    astigmatism_map = {'No': 1, 'Yes': 2}
    tear_rate_map = {'Reduced': 1, 'Normal': 2}
    lens_rec_map = {'Yes': 1, 'No': 2}

    for row in dbTraining:
        row_in_x = [age_map[row[0]], prescription_map[row[1]], astigmatism_map[row[2]], tear_rate_map[row[3]]]
        X.append(row_in_x)

    #Transform the original categorical training classes to numbers and add to the vector Y.
    #For instance Yes = 1 and No = 2, Y = [1, 1, 2, 2, ...]
    #--> add your Python code here
    
    for row in dbTraining:
        row_in_y = [lens_rec_map[row[4]]]
        Y.append(row_in_y)

    accuracy_list = []
    #Loop your training and test tasks 10 times here
    for i in range (10):
        num_of_predictions = 0
        correct_predictions = 0

        # fitting the decision tree to the data using entropy as your impurity measure and maximum depth = 5
        # --> add your Python code here
        clf = tree.DecisionTreeClassifier(criterion = 'entropy', max_depth = 5)
        clf = clf.fit(X, Y)

        #Read the test data and add this data to dbTest
        #--> add your Python code here
        dbTest = []
        for _, row in df_test.iterrows():
            dbTest.append(row.tolist())
        
        for data in dbTest:
            #Transform the features of the test instances to numbers following the same strategy done during training,
            #and then use the decision tree to make the class prediction. For instance: class_predicted = clf.predict([[3, 1, 2, 1]])[0]
            #where [0] is used to get an integer as the predicted class label so that you can compare it with the true label
            #--> add your Python code here
            data = [age_map[data[0]], prescription_map[data[1]], astigmatism_map[data[2]], tear_rate_map[data[3]], lens_rec_map[data[4]]]
            class_predicted = clf.predict([data[0:4]])[0]

            #Compare the prediction with the true label (located at data[4]) of the test instance to start calculating the accuracy.
            #--> add your Python code here

            num_of_predictions += 1

            if (class_predicted == data[4]):
                correct_predictions += 1
            else:
                continue

            #Find the average of this model during the 10 runs (training and test set)
            #--> add your Python code here
        current_accuracy = correct_predictions / num_of_predictions
        accuracy_list.append(current_accuracy)

    avg_accuracy = sum(accuracy_list) / len(accuracy_list)

    #Print the average accuracy of this model during the 10 runs (training and test set).
    #Your output should be something like that: final accuracy when training on contact_lens_training_1.csv: 0.2
    #--> add your Python code here
    print("final accuracy when training on " + ds + ": " + str(avg_accuracy))




