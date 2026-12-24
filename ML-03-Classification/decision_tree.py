import os
import pickle
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, precision_score , recall_score , f1_score , classification_report

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULT_CSV_DIR = os.path.join(BASE_DIR , "result_csv")
MODEL_DIR = os.path.join(BASE_DIR , "model")

os.makedirs(RESULT_CSV_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

def decision_tree():

    print("DECISION TREE...")

    train_path = os.path.join(RESULT_CSV_DIR , "train_data.csv")
    test_path = os.path.join(RESULT_CSV_DIR , "test_data.csv")

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    #cut answer out of data
    target_col = "mag_class"
    x_train = train_df.drop(columns = [target_col])
    x_test = test_df[target_col]

    y_train = train_df.drop(columns = [target_col])
    y_test = test_df[target_col]

    #train data
    clf = DecisionTreeClassifier(random_state=42)
    clf.fit(x_train , y_train)

    y_train_pred = clf.predict(X_train)
    y_test_pred = clf.predict(X_test)


if __name__ == "__main__":
    decision_tree()