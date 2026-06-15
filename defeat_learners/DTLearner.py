""""""  		  	   		 	   			  		 			     			  	 
"""  		  	   		 	   			  		 			     			  	 
A simple wrapper for linear regression.  (c) 2015 Tucker Balch  		  	   		 	   			  		 			     			  	 
Note, this is NOT a correct DTLearner; Replace with your own implementation.  		  	   		 	   			  		 			     			  	 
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
GT User ID: tb34 (replace with your User ID)  		  	   		 	   			  		 			     			  	 
GT ID: 900897987 (replace with your GT ID)  		  	   		 	   			  		 			     			  	 
"""  		  	   		 	   			  		 			     			  	 
  		  	   		 	   			  		 			     			  	 
import warnings  		  	   		 	   			  		 			     			  	 
  		  	   		 	   			  		 			     			  	 
import numpy as np  		  	   		 	   			  		 			     			  	 
  		  	   		 	   			  		 			     			  	 
  		  	   		 	   			  		 			     			  	 
class DTLearner(object):
    """  		  	   		 	   			  		 			     			  	 
    This is a decision tree learner object that is implemented incorrectly. You should replace this DTLearner with  		  	   		 	   			  		 			     			  	 
    your own correct DTLearner from Project 3.  		  	   		 	   			  		 			     			  	 
  		  	   		 	   			  		 			     			  	 
    :param leaf_size: The maximum number of samples to be aggregated at a leaf, defaults to 1.  		  	   		 	   			  		 			     			  	 
    :type leaf_size: int  		  	   		 	   			  		 			     			  	 
    :param verbose: If “verbose” is True, your code can print out information for debugging.  		  	   		 	   			  		 			     			  	 
        If verbose = False your code should not generate ANY output. When we test your code, verbose will be False.  		  	   		 	   			  		 			     			  	 
    :type verbose: bool  		  	   		 	   			  		 			     			  	 
    """

    def __init__(self, leaf_size=1, verbose=False):
        self.leaf_size = leaf_size
        self.tree = None

    def author(self):
        """  		  	   		 	   			  		 			     			  	 
        :return: The GT username of the student  		  	   		 	   			  		 			     			  	 
        :rtype: str  		  	   		 	   			  		 			     			  	 
        """
        return "pamin33"  # replace tb34 with your Georgia Tech username
    def _build_tree(self, data_X, data_Y):
        # Check if leaf
        if data_X.shape[0] <= self.leaf_size:
            return np.array([[-1, np.mean(data_Y), np.nan, np.nan]])

        # Find best split
        # This is a simplified version; you should implement criteria to choose the best feature to split on
        best_feature = 0  # Placeholder for the feature index with the best split
        split_val = np.median(data_X[:, best_feature])
        if len(np.unique(data_X[:, best_feature])) == 1:  # If all values are the same, make leaf
            return np.array([[-1, np.mean(data_Y), np.nan, np.nan]])

        left_indices = data_X[:, best_feature] <= split_val
        right_indices = data_X[:, best_feature] > split_val
        left_tree = self._build_tree(data_X[left_indices], data_Y[left_indices])
        right_tree = self._build_tree(data_X[right_indices], data_Y[right_indices])
        if left_tree.shape[0] == 1 and right_tree.shape[0] == 1:  # Prevent splitting if both sides are leaves
            return np.array([[-1, np.mean(data_Y), np.nan, np.nan]])

        root = np.array([[best_feature, split_val, 1, left_tree.shape[0] + 1]])
        return np.vstack((root, left_tree, right_tree))

    def add_evidence(self, data_X, data_Y):
        self.tree = self._build_tree(data_X, data_Y)

    def query(self, points):
        predictions = np.array([self._query_point(point) for point in points])
        return predictions

    def _query_point(self, point):
        node = 0
        while self.tree[node, 0] != -1:
            feature, split_val, left, right = self.tree[node]
            node += int(left if point[int(feature)] <= split_val else right)
        return self.tree[node, 1]


if __name__ == "__main__":
    # Example usage
    X = np.array([[1, 2], [3, 4], [5, 6], [7, 8], [9, 10]])
    Y = np.array([1.1, 2.3, 3.3, 4.6, 5.8])
    learner = DTLearner(leaf_size=1)
    learner.add_evidence(X, Y)
    print("Queries:", learner.query(X))
