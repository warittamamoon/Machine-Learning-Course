import os
import joblib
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
    x_train = train_df.drop(columns=[target_col])
    x_test = test_df.drop(columns=[target_col])

    y_train = train_df[target_col]
    y_test = test_df[target_col]

    #train data
    clf = DecisionTreeClassifier(random_state=42)
    clf.fit(x_train , y_train)

    #answer form model
    y_train_pred = clf.predict(x_train)
    y_test_pred = clf.predict(x_test)

    train_acc = accuracy_score(y_train, y_train_pred)
    test_acc = accuracy_score(y_test, y_test_pred)
    precision = precision_score(y_test, y_test_pred, average="macro")
    recall = recall_score(y_test, y_test_pred, average="macro")
    f1 = f1_score(y_test, y_test_pred, average="macro")

    print(f"Tree Depth:  {clf.get_depth()}")
    print(f"Num Leaves:  {clf.get_n_leaves()}")
    print(f"Train Acc:   {train_acc:.4f}")
    print(f"Test Acc:    {test_acc:.4f}")
    print(f"Precision:   {precision:.4f} (macro)")
    print(f"Recall:      {recall:.4f} (macro)")
    print(f"F1-Score:    {f1:.4f} (macro)")

    print("\n--- Classification Report (Test Set) ---")
    print(classification_report(y_test, y_test_pred, digits=4))

    #save data
    os.makedirs("model", exist_ok=True)
    joblib.dump(clf, "model/dt_baseline.pkl")

if __name__ == "__main__":
    decision_tree()


    # first run with out tune
    #DECISION TREE...
    #Tree Depth:  49
    #Num Leaves:  27556
    #Train Acc:   0.9999
    #Test Acc:    0.4872
    #Precision:   0.4897 (macro)
    #Recall:      0.4900 (macro)
    #F1-Score:    0.4898 (macro)


    #--- Classification Report (Test Set) ---
    #          precision    recall  f1-score   support

    #    High     0.5874    0.5928    0.5901      6673
    #     Low     0.4742    0.4678    0.4710      7007
    #  Medium     0.4075    0.4093    0.4084      7315

    #accuracy                          0.4872     20995
    #macro avg     0.4897    0.4900    0.4898     20995
    #weighted avg  0.4869    0.4872    0.4870     20995