""""""  		  	   		 	   			  		 			     			  	 
"""  		  	   		 	   			  		 			     			  	 
template for generating data to fool learners (c) 2016 Tucker Balch  		  	   		 	   			  		 			     			  	 
Copyright 2018, Georgia Institute of Technology (Georgia Tech)  		  	   		 	   			  		 			     			  	 
Atlanta, Georgia 30332  		  	   		 	   			  		 			     			  	 
All Rights Reserved  		  	   		 	   			  		 			     			  	 
  		  	   		 	   			  		 			     			  	 
Template code for CS 4646/7646  		  	   		 	   			  		 			     			  	 
  		  	   		 	   			  		 			     			  	 
Georgia Tech asserts copyright ownership of this template and all derivative  		  	   		 	   			  		 			     			  	 
works, including solutions to the projects assigned in this course. Students  		  	   		 	   			  		 			     			  	 
and other users of this template code are advised not to share it with others  		  	   		 	   			  		 			     			  	 
or to make it available on publicly viewable websites including repositories  		  	   		 	   			  		 			     			  	 
such as github and gitlab.  This copyright statement should not be removed  		  	   		 	   			  		 			     			  	 
or edited.  		  	   		 	   			  		 			     			  	 
  		  	   		 	   			  		 			     			  	 
We do grant permission to share solutions privately with non-students such  		  	   		 	   			  		 			     			  	 
as potential employers. However, sharing with other current or future  		  	   		 	   			  		 			     			  	 
students of CS 7646 is prohibited and subject to being investigated as a  		  	   		 	   			  		 			     			  	 
GT honor code violation.  		  	   		 	   			  		 			     			  	 
  		  	   		 	   			  		 			     			  	 
-----do not edit anything above this line---  		  	   		 	   			  		 			     			  	 
  		  	   		 	   			  		 			     			  	 
Student Name: Tucker Balch (replace with your name)  		  	   		 	   			  		 			     			  	 
GT User ID: pamin33 (replace with your User ID)  		  	   		 	   			  		 			     			  	 
GT ID: 903961442 (replace with your GT ID)  		  	   		 	   			  		 			     			  	 
"""  		  	   		 	   			  		 			     			  	 
  		  	   		 	   			  		 			     			  	 
import math  		  	   		 	   			  		 			     			  	 
  		  	   		 	   			  		 			     			  	 
import numpy as np  		  	   		 	   			  		 			     			  	 
  		  	   		 	   			  		 			     			  	 
  		  	   		 	   			  		 			     			  	 
# this function should return a dataset (X and Y) that will work  		  	   		 	   			  		 			     			  	 
# better for linear regression than decision trees  		  	   		 	   			  		 			     			  	 
def best_4_lin_reg(seed):
    np.random.seed(seed)
    num_examples = np.random.randint(10, 1001)
    num_features = np.random.randint(2, 11)
    X = np.random.uniform(-10, 10, (num_examples, num_features))
    Y = np.sum(X, axis=1) + np.random.normal(0, 1, num_examples)
    return X, Y

def best_4_dt(seed):
    np.random.seed(seed)
    num_examples = np.random.randint(10, 1001)
    num_features = np.random.randint(2, 11)
    X = np.random.uniform(-1, 1, (num_examples, num_features))
    Y = np.zeros(num_examples)

    for i in range(num_examples):
        if X[i, 0] < -0.5:
            Y[i] = (X[i, 1] ** 2) + np.sin(X[i, 2] * np.pi) + np.random.normal(0, 0.25)
        elif X[i, 0] < 0.5:
            Y[i] = (X[i, 1] ** 3) - np.cos(X[i, 2] * np.pi) + np.random.normal(0, 0.5)
        else:
            Y[i] = np.log(np.abs(X[i, 1]) + 1) + (X[i, 2] ** 2) + np.random.normal(0, 0.75)

    return X, Y
  		  	   		 	   			  		 			     			  	 
  		  	   		 	   			  		 			     			  	 
def author():  		  	   		 	   			  		 			     			  	 
    """  		  	   		 	   			  		 			     			  	 
    :return: The GT username of the student  		  	   		 	   			  		 			     			  	 
    :rtype: str  		  	   		 	   			  		 			     			  	 
    """  		  	   		 	   			  		 			     			  	 
    return "pamin33"  # Change this to your user ID
  		  	   		 	   			  		 			     			  	 
  		  	   		 	   			  		 			     			  	 
if __name__ == "__main__":
    seed = 5
    X_lin, Y_lin = best_4_lin_reg(seed)
    X_dt, Y_dt = best_4_dt(seed)
    print("Linear Regression Dataset:", X_lin.shape, Y_lin.shape)
    print("Decision Tree Dataset:", X_dt.shape, Y_dt.shape)
