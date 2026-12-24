import os
import joblib
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
)


def fine_tune():
    train_df = pd.read_csv("result_csv/train_data.csv")
    test_df = pd.read_csv("result_csv/test_data.csv")

    target_col = "mag_class"
    x_train = train_df.drop(columns=[target_col])
    y_train = train_df[target_col]
    x_test = test_df.drop(columns=[target_col])
    y_test = test_df[target_col]

    # set paramiter
    param_grid = {
        "criterion": ["gini", "entropy"],
        "max_depth": [8, 10, 12, 15, 20],
        "min_samples_split": [10, 20, 50],
        "min_samples_leaf": [5, 10, 20],
    }

    # find the best setting
    dt = DecisionTreeClassifier(random_state=42)
    grid_search = GridSearchCV(
        estimator=dt,
        param_grid=param_grid,
        cv=5,
        scoring="f1_macro",
        n_jobs=-1,
        verbose=1,
    )
    grid_search.fit(x_train, y_train)

    best_model = grid_search.best_estimator_
    print("\n--- Best Parameters ---")
    print(grid_search.best_params_)
    print(f"Best CV F1-Macro: {grid_search.best_score_:.4f}")

    # check answer
    y_train_pred = best_model.predict(x_train)
    y_test_pred = best_model.predict(x_test)

    print("\n--- Tuned Decision Tree Results ---")
    print(f"Tree Depth:  {best_model.get_depth()}")
    print(f"Num Leaves:  {best_model.get_n_leaves()}")
    print(f"Train Acc:   {accuracy_score(y_train, y_train_pred):.4f}")
    print(f"Test Acc:    {accuracy_score(y_test, y_test_pred):.4f}")
    print(f"Precision:   {precision_score(y_test, y_test_pred, average='macro'):.4f} (macro)")
    print(f"Recall:      {recall_score(y_test, y_test_pred, average='macro'):.4f} (macro)")
    print(f"F1-Score:    {f1_score(y_test, y_test_pred, average='macro'):.4f} (macro)")

    print("\n--- Classification Report (Test Set) ---")
    print(classification_report(y_test, y_test_pred, digits=4))

    # save best answer
    os.makedirs("model", exist_ok=True)
    joblib.dump(best_model, "model/dt_tuned.pkl")
    print("Saved tuned model to model/dt_tuned.pkl")


if __name__ == "__main__":
    fine_tune()