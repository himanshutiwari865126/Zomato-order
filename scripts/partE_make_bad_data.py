"""Write a copy of the training data with one constant column, to show a failing gate."""
import os

import pandas as pd

os.makedirs("logs", exist_ok=True)
bad = pd.read_csv("data/train.csv")
bad["items"] = 2
bad.to_csv("logs/train_bad.csv", index=False)
print("wrote logs/train_bad.csv with constant 'items'")
