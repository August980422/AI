import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression


class ZScoreMedianImputer(BaseEstimator, TransformerMixin):
    def __init__(self):
        self.means_ = None
        self.std_ = None
        self.medians_ = None

    def fit(self, X, y=None):
        self.means_ = np.mean(X, axis=0)
        self.std_ = np.std(X, axis=0)
        self.medians_ = np.median(X, axis=0)
        return self

    def transform(self, X):
        X_copy = np.copy(X)
        outliers = np.abs(X_copy - self.means_) > 3 * self.std_
        X_copy[outliers] = np.where(outliers, self.medians_, X_copy)
        return X_copy


X_train = np.array([[1.0, 20], [2.0, 22], [1.5, 21], [999.0, 19], [2.5, 23], [1.8, 20]])
y_train = np.array([100, 120, 110, 105, 130, 115])

pipeline = Pipeline(
    [
        ("imputer", ZScoreMedianImputer()),
        ("scaler", StandardScaler()),
        ("classifier", LinearRegression()),
    ]
)

pipeline.fit(X_train, y_train)
