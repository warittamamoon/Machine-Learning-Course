import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay

os.makedirs("result_plot", exist_ok=True)

test_df = pd.read_csv("result_csv/test_data.csv")
x_test = test_df.drop(columns=["mag_class"])
y_test = test_df["mag_class"]

dt_tuned = joblib.load("model/dt_tuned.pkl")
y_pred = dt_tuned.predict(x_test)

# 1. Confusion Matrix
ConfusionMatrixDisplay.from_predictions(
    y_test, y_pred, labels=["Low", "Medium", "High"], cmap="Greens"
)
plt.title("Confusion Matrix (Tuned Decision Tree)")
plt.tight_layout()
plt.savefig("result_plot/confusion_matrix.png", dpi=150)
plt.close()

# 2. Feature Importance
pd.Series(dt_tuned.feature_importances_, index=x_test.columns).sort_values().plot(kind="barh")
plt.title("Feature Importance (Tuned Decision Tree)")
plt.tight_layout()
plt.savefig("result_plot/feature_importance.png", dpi=150)
plt.close()

print("Saved 2 plots in result_plot/")