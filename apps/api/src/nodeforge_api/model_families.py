"""CPU estimators and task-specific output contracts for typed pipelines.

Training owns every fitted transform. Inference never refits on incoming samples.
Transductive clusterers use an explicit nearest-core/centroid assignment extension.
"""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    IsolationForest,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import (
    ElasticNet,
    Lasso,
    LinearRegression,
    LogisticRegression,
    Ridge,
)
from sklearn.metrics import silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.naive_bayes import GaussianNB, MultinomialNB
from sklearn.neighbors import (
    KNeighborsClassifier,
    KNeighborsRegressor,
    NearestNeighbors,
)
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.svm import SVC, SVR, OneClassSVM
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from nodeforge_api.forecasting import LaggedForecaster
from nodeforge_api.localization import message

CATALOG: dict[str, list[str]] = json.loads(
    Path(__file__).with_name("model_catalog.json").read_text()
)
UNSUPERVISED = {
    "clustering",
    "anomaly_detection",
    "dimensionality_reduction",
    "retrieval",
}
IMAGE_TASKS = {"image_translation", "image_segmentation", "image_restoration"}
CLASSIFICATION = {"classification", "text_classification"}


def text_column(frame: Any) -> list[str]:
    if not isinstance(frame, pd.DataFrame) or frame.shape[1] != 1:
        raise ValueError(message("families.text_column"))
    return [str(value) for value in frame.iloc[:, 0].fillna("")]


class ClusterAssignment(BaseEstimator):  # type: ignore[misc]
    """Assign new rows by core radius or training cluster centroid."""

    def __init__(self, algorithm: str, params: dict[str, Any]):
        self.algorithm, self.params = algorithm, params

    def fit(self, x: Any, y: Any = None) -> "ClusterAssignment":
        array = np.asarray(x, dtype=float)
        estimator: Any = (
            DBSCAN(eps=self.params["eps"], min_samples=self.params["min_samples"])
            if self.algorithm == "dbscan"
            else AgglomerativeClustering(n_clusters=self.params["n_clusters"])
        )
        self.labels_ = estimator.fit_predict(array)
        if self.algorithm == "dbscan":
            indices = estimator.core_sample_indices_
            self.references_ = array[indices]
            self.reference_labels_ = self.labels_[indices]
        else:
            labels = np.unique(self.labels_)
            self.references_ = np.asarray(
                [array[self.labels_ == k].mean(axis=0) for k in labels]
            )
            self.reference_labels_ = labels
        return self

    def predict(self, x: Any) -> Any:
        if not len(self.references_):
            return np.full(len(x), -1)
        neighbor = NearestNeighbors(n_neighbors=1).fit(self.references_)
        distances, indices = neighbor.kneighbors(x)
        result = self.reference_labels_[indices[:, 0]].copy()
        if self.algorithm == "dbscan":
            result[distances[:, 0] > self.params["eps"]] = -1
        return result


class Retrieval(BaseEstimator):  # type: ignore[misc]
    """Persist a training-only index; return stable source sample IDs and distances."""

    def __init__(self, count: int, text: bool = False):
        self.count, self.text = count, text

    def fit(self, x: Any, ids: list[str]) -> "Retrieval":
        self.ids_ = np.asarray(ids)
        self.vectorizer_ = TfidfVectorizer(max_features=20000) if self.text else None
        matrix = (
            self.vectorizer_.fit_transform(text_column(x)) if self.vectorizer_ else x
        )
        self.index_ = NearestNeighbors(
            n_neighbors=min(self.count, len(ids)),
            metric="cosine" if self.text else "euclidean",
        ).fit(matrix)
        return self

    def predict(self, x: Any) -> Any:
        matrix = self.vectorizer_.transform(text_column(x)) if self.vectorizer_ else x
        distances, indices = self.index_.kneighbors(matrix)
        result = np.empty((len(x), indices.shape[1] * 2), dtype=object)
        for k in range(indices.shape[1]):
            result[:, 2 * k], result[:, 2 * k + 1] = (
                self.ids_[indices[:, k]],
                distances[:, k],
            )
        return result


def estimator_for(params: dict[str, Any]) -> Any:
    task, name = params["task"], params["algorithm"]
    if name not in CATALOG.get(task, []):
        raise ValueError(
            message("runtime.choose_an_algorithm_compatible_with_the_model_17ca89")
        )
    classification = task in CLASSIFICATION
    if name == "lagged_ridge":
        return LaggedForecaster(params["history"], params["horizon"], params["alpha"])
    if name == "random_forest":
        cls: Any = RandomForestClassifier if classification else RandomForestRegressor
        return cls(
            n_estimators=params["n_estimators"],
            max_depth=params["max_depth"],
            random_state=42,
            n_jobs=1,
        )
    if name == "decision_tree":
        cls = DecisionTreeClassifier if classification else DecisionTreeRegressor
        return cls(max_depth=params["max_depth"], random_state=42)
    if name in ("svm", "svr"):
        cls = SVC if classification else SVR
        return cls(C=params["c"])
    if name == "knn":
        cls = KNeighborsClassifier if classification else KNeighborsRegressor
        return cls(n_neighbors=params["n_neighbors"])
    if name == "gradient_boosting":
        cls = (
            GradientBoostingClassifier if classification else GradientBoostingRegressor
        )
        return cls(
            n_estimators=params["n_estimators"],
            max_depth=params["max_depth"],
            random_state=42,
        )
    if name == "mlp":
        cls = MLPClassifier if classification else MLPRegressor
        return cls(
            hidden_layer_sizes=(64, 32), max_iter=params["epochs"], random_state=42
        )
    if name in ("ridge", "lasso", "elastic_net"):
        cls = {"ridge": Ridge, "lasso": Lasso, "elastic_net": ElasticNet}[name]
        return cls(alpha=params["alpha"])
    if name == "quantile":
        return GradientBoostingRegressor(
            loss="quantile",
            alpha=params["quantile"],
            n_estimators=params["n_estimators"],
            max_depth=params["max_depth"],
            random_state=42,
        )
    if name == "logistic_regression":
        return LogisticRegression(C=params["c"], max_iter=2000)
    if name == "linear_regression":
        return LinearRegression()
    if name == "naive_bayes":
        return GaussianNB()
    if name == "kmeans":
        return KMeans(n_clusters=params["n_clusters"], n_init=10, random_state=42)
    if name == "gaussian_mixture":
        return GaussianMixture(n_components=params["n_clusters"], random_state=42)
    if name in ("dbscan", "agglomerative"):
        return ClusterAssignment(name, params)
    if name == "isolation_forest":
        return IsolationForest(
            n_estimators=params["n_estimators"],
            contamination=params["contamination"],
            random_state=42,
            n_jobs=1,
        )
    if name == "one_class_svm":
        return OneClassSVM(nu=params["contamination"])
    if name in ("pca", "truncated_svd"):
        cls = PCA if name == "pca" else TruncatedSVD
        return cls(n_components=params["n_components"], random_state=42)
    if name in ("nearest_neighbors", "text_retrieval"):
        return Retrieval(params["n_neighbors"], text=name == "text_retrieval")
    if name.startswith("tfidf_"):
        classifier: Any = (
            LogisticRegression(C=params["c"], max_iter=2000)
            if name == "tfidf_logistic"
            else MultinomialNB(alpha=params["alpha"])
        )
        return Pipeline(
            [
                ("text", FunctionTransformer(text_column)),
                ("tfidf", TfidfVectorizer(max_features=20000)),
                ("classifier", classifier),
            ]
        )
    raise ValueError(
        message("runtime.choose_an_algorithm_compatible_with_the_model_17ca89")
    )


def fit(estimator: Any, params: dict[str, Any], training: dict[str, Any]) -> None:
    if params["task"] == "retrieval":
        estimator.fit(training["X"], training["ids"])
    elif params["task"] in UNSUPERVISED:
        estimator.fit(training["X"])
    else:
        y = training["y"]
        if y.isna().any():
            raise ValueError(message("families.target_required"))
        estimator.fit(
            training["X"], y.astype(str) if params["task"] in CLASSIFICATION else y
        )


def predict(estimator: Any, task: str, x: Any) -> Any:
    return (
        estimator.transform(x)
        if task == "dimensionality_reduction"
        else estimator.predict(x)
    )


def prediction_frame(
    ids: Any, predicted: Any, actual: Any = None, task: str = ""
) -> pd.DataFrame:
    result = pd.DataFrame({"sample_id": ids})
    array = np.asarray(predicted)
    if array.ndim == 1:
        if actual is not None:
            result["actual"] = actual
        result["predicted"] = array
    else:
        for i in range(array.shape[1]):
            name = (
                (f"neighbor_{i // 2 + 1}" if i % 2 == 0 else f"distance_{i // 2 + 1}")
                if task == "retrieval"
                else f"component_{i + 1}"
            )
            result[name] = array[:, i]
    return result


def unsupervised_score(payload: dict[str, Any]) -> dict[str, Any]:
    task, predicted = payload["task"], np.asarray(payload["predicted"])
    metrics: dict[str, Any] = {"samples": len(predicted)}
    if task == "clustering":
        keep = predicted != -1
        labels = predicted[keep]
        count = len(np.unique(labels))
        metrics.update(clusters=count, noise_fraction=float((~keep).mean()))
        metrics["silhouette"] = (
            float(
                silhouette_score(
                    np.asarray(payload["features"])[keep],
                    labels,
                    sample_size=min(2000, len(labels)),
                    random_state=42,
                )
            )
            if 1 < count < len(labels)
            else None
        )
    elif task == "anomaly_detection":
        metrics["anomaly_fraction"] = float((predicted == -1).mean())
    elif task == "dimensionality_reduction":
        metrics["components"] = predicted.shape[1]
        estimator = payload["estimator"]
        metrics["explained_variance_ratio"] = float(
            estimator.explained_variance_ratio_.sum()
        )
    elif task == "retrieval":
        metrics["mean_nearest_distance"] = float(predicted[:, 1].astype(float).mean())
    return metrics
