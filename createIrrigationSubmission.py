import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import LabelEncoder


class ManualTargetEncoder(BaseEstimator, TransformerMixin):
    def __init__(self):
        self.mappings_ = {}
        self.global_mean_ = None
        self.columns_ = None

    def fit(self, X, y):
        if isinstance(X, np.ndarray):
            X = pd.DataFrame(X, columns=[f"col_{i}" for i in range(X.shape[1])])

        self.columns_ = X.columns
        self.global_mean_ = float(np.mean(y))
        self.mappings_ = {}

        for col in self.columns_:
            joined = pd.concat(
                [X[col], pd.Series(y, index=X.index, name="target")], axis=1
            )
            self.mappings_[col] = joined.groupby(col)["target"].mean().to_dict()

        return self

    def transform(self, X):
        if isinstance(X, np.ndarray):
            X = pd.DataFrame(X, columns=self.columns_)

        X = X.copy()
        for col in self.columns_:
            X[col] = X[col].map(self.mappings_[col]).fillna(self.global_mean_)

        return X.values


def preprocessDf(df, dateColumn):
    processed = df.copy()

    for col in processed.select_dtypes(include=["string"]).columns:
        processed[col] = processed[col].astype("object")

    if dateColumn and dateColumn in processed.columns:
        dt = pd.to_datetime(processed[dateColumn])
        dateFeatures = pd.DataFrame(
            {
                "year": dt.dt.year,
                "day_of_week": dt.dt.dayofweek,
                "quarter": dt.dt.quarter,
                "is_weekend": (dt.dt.dayofweek >= 5).astype(int),
                "month": dt.dt.month,
                "day_of_year": dt.dt.dayofyear,
            },
            index=processed.index,
        )
        dateFeatures["month_sin"] = np.sin(2 * np.pi * dateFeatures["month"] / 12)
        dateFeatures["month_cos"] = np.cos(2 * np.pi * dateFeatures["month"] / 12)
        processed = pd.concat([processed.drop(columns=[dateColumn]), dateFeatures], axis=1)

    return processed


def resolveModelPath():
    candidates = [
        Path("/Users/chenyige/Documents/python/001_machineLearning/fitted_pipeline.pkl"),
        Path("/Users/chenyige/Documents/python/001_machineLearning/ml/fitted_pipeline.pkl"),
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError("No fitted pipeline found in expected locations.")


def main():
    trainPath = "/Users/chenyige/Documents/python/001_machineLearning/datasets/irrigationTrain.csv"
    testPath = "/Users/chenyige/Documents/python/001_machineLearning/datasets/irrigationTest.csv"
    outputPath = "/Users/chenyige/Documents/python/001_machineLearning/ml/irrigation_submission.csv"

    targetCol = "Irrigation_Need"
    dateColumn = "Date"
    topFeatures = []
    dropToAvoidLeakage = []

    trainDf = pd.read_csv(trainPath)
    testDf = pd.read_csv(testPath)

    testIds = testDf["id"].copy()

    trainDf = preprocessDf(trainDf, dateColumn)
    testDf = preprocessDf(testDf, dateColumn)

    yRaw = trainDf[targetCol].copy()
    XTrain = trainDf.drop(columns=[targetCol])
    XTest = testDf.copy()

    if topFeatures:
        XTrain = XTrain[topFeatures]
        XTest = XTest[topFeatures]

    if dropToAvoidLeakage:
        colsToDrop = [c for c in dropToAvoidLeakage if c in XTrain.columns]
        XTrain = XTrain.drop(columns=colsToDrop)
        XTest = XTest.drop(columns=colsToDrop)

    # Re-create training label mapping to decode predicted class indices.
    labelEncoder = LabelEncoder().fit(yRaw)

    modelPath = resolveModelPath()
    pipeline = joblib.load(modelPath)

    predEncoded = pipeline.predict(XTest)
    predLabels = labelEncoder.inverse_transform(predEncoded.astype(int))

    submissionDf = pd.DataFrame(
        {
            "id": testIds,
            "Irrigation_Need": predLabels,
        }
    )
    submissionDf.to_csv(outputPath, index=False)

    print(f"Loaded pipeline from: {modelPath}")
    print(f"Wrote submission to: {outputPath}")
    print(submissionDf.head(5))


if __name__ == "__main__":
    main()