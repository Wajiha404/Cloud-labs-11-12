# Cloud Computing Labs 11–12: Red Wine Quality

Cloud Computing Lab (CS-454 L), Ziauddin University, Fall 2026.

- **Lab 11:** data cleaning, preprocessing and exploration
- **Lab 12:** machine learning model training and evaluation

## Files

| File | Purpose |
| --- | --- |
| `Cloud_Computing_ML_Lab.ipynb` | Both labs as a notebook, with outputs |
| `labs.py` | The same code as a script |
| `requirements.txt` | Python packages |
| `winequality-red.csv` | Input data, 1,599 rows and 12 columns |
| `wine-clean.csv` | Cleaned data produced by Lab 11 |
| `exploration.png` | Quality, alcohol, acidity and correlation plots |
| `confusion.png` | Test confusion matrix |
| `wine-model.joblib` | Trained model, saved with scikit-learn 1.9.1 |
| `results.txt` | Full text output of `labs.py` |

## Run it

Locally:

```
python -m pip install -r requirements.txt
python labs.py
```

In Google Colab: open the notebook, run all cells and upload `winequality-red.csv` when asked. The last cell saves the outputs to Google Drive.

If `wine-model.joblib` gives a version warning, run `labs.py` to train it again.

## Results

Cleaning found no missing values and removed 240 duplicate rows, leaving 1,359.

The target is class 1 for quality 6 or above. The split is 1,087 training and 272 test rows.

| Model | Five-fold macro F1 (training rows) |
| --- | --- |
| Logistic regression | 0.730 |
| Decision tree | 0.681 |
| Random forest | **0.743** |

The random forest was selected and reached 77.57% accuracy on the test rows.

## Credits

- Data: P. Cortez et al. (2009), Wine Quality, [UCI](https://archive.ics.uci.edu/dataset/186/wine+quality), also on [Kaggle](https://www.kaggle.com/datasets/uciml/red-wine-quality-cortez-et-al-2009)
- Code: from the Cloud Computing lab report by Ali Haider
# Cloud-labs-11-12
