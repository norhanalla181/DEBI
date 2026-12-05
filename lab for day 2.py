"""Lecture 04 lab.

How to work through this file:
  1. Run the tests once to see what is missing:   pytest test_lab.py -k core
     Every core test fails at first with NotImplementedError. That is expected.
  2. Take the first function below. Read its docstring: what it returns, its inputs, the Steps and the Example.
  3. Delete the line `raise NotImplementedError` and write the function by following the Steps.
  4. Run the tests again. When that function's test passes, move to the next function.
     If a test fails, read its last lines: they show the value you returned and the value expected.
  5. When all core tests pass, try stretch (pytest -k stretch), then challenge.

Try a function on its own:   python -c "from lab import *; print(FUNCTION_NAME(INPUTS))"
AI rule: no AI-generated code for core functions; AI may explain errors and concepts.
"""
import numpy as np
from sklearn.cluster import KMeans
from sklearn.datasets import load_breast_cancer, load_diabetes
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import accuracy_score, r2_score, silhouette_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest , f_classif


# Core: everyone completes these

#####
def split_train_test(X: np.ndarray, y: np.ndarray, seed: int = 0) -> tuple:
    """Split the data into a training part (75%) and a test part (25%) that stays locked until the end.

    For classification (y has 20 or fewer distinct values) the split keeps the class proportions the same
    in both parts ("stratify"), so a rare class is not missing from the test part by chance.

    Args:
        X: features, shape (n, d).
        y: targets, shape (n,).
        seed: fixes the random shuffle, so everyone gets the same split.

    Returns:
        A tuple (X_train, X_test, y_train, y_test).

    Steps:
        1. `stratify = y if len(np.unique(y)) <= 20 else None`.
        2. Return `train_test_split(X, y, test_size=0.25, random_state=seed, stratify=stratify)`.

    Example:
        >>> X_train, X_test, y_train, y_test = split_train_test(np.zeros((100, 2)), np.arange(100) % 2)
        >>> len(X_train), len(X_test)
        (75, 25) """

    stratify = y if len(np.unique(y)) <= 20 else None 

    return train_test_split(X,y,test_size=0.25,random_state=seed,stratify=stratify)


    #raise NotImplementedError


def regression_baselines(seed: int = 0) -> dict[str, float]:
    """Compare a baseline that ignores the features with a real model, on the diabetes data.

    The baseline (DummyRegressor) always predicts the mean of the training targets, so its test R^2 is
    close to 0. A useful model must beat it.

    Args:
        seed: passed to split_train_test.

    Returns:
        {"dummy": test R^2 of the baseline, "linear": test R^2 of the linear model}.

    Steps:
        1. `X, y = load_diabetes(return_X_y=True)` and split with split_train_test(X, y, seed).
        2. Make the two models: `DummyRegressor()` and `make_pipeline(StandardScaler(), LinearRegression())`.
        3. For each: fit on the training part, predict the test part, score with `r2_score(y_test, predictions)`.
        4. Return the two scores as floats in a dict.
    """
    #1
    X, y = load_diabetes(return_X_y = True) 
    X_train ,X_test , y_train , y_test = split_train_test(X, y , seed )

    #2
    dummy = DummyRegressor()
    dummy.fit(X_train,y_train)
    dummy_predictions = dummy.predict(X_test)
    dummy_score =r2_score(y_test , dummy_predictions)

    #3
    linear = make_pipeline(StandardScaler(), LinearRegression())
    linear.fit(X_train , y_train)
    linear_predictions= linear.predict(X_test)
    linear_score =r2_score(y_test , linear_predictions)

    #4
    return{ "dummy" : float(dummy_score) ,
            "linear" : float(linear_score)}

    
    #raise NotImplementedError


def confusion_counts(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, int]:
    """Count the four kinds of outcome of a binary classifier. Label 1 is the positive class. No sklearn.

        tp (true positive):  actually 1, predicted 1
        fp (false positive): actually 0, predicted 1   (a false alarm)
        fn (false negative): actually 1, predicted 0   (a miss)
        tn (true negative):  actually 0, predicted 0

    Args:
        y_true: the real labels, 0 or 1, shape (n,).
        y_pred: the predicted labels, 0 or 1, shape (n,).

    Returns:
        {"tp": ..., "fp": ..., "fn": ..., "tn": ...} with Python ints.

    Steps:
        1. `(y_true == 1) & (y_pred == 1)` is True exactly for the true positives; `.sum()` counts them.
        2. Do the same for the other three cases.
        3. Wrap each count in `int(...)`.

    Example:
        >>> confusion_counts(np.array([1, 1, 0, 0]), np.array([1, 0, 1, 0]))
        {'tp': 1, 'fp': 1, 'fn': 1, 'tn': 1}
    """

    tp = int(((y_true == 1) & (y_pred == 1).sum()))
    fp = int(((y_true == 0) & (y_pred == 1).sum()))
    fn = int(((y_true == 1) & (y_pred == 0).sum()))
    tn = int(((y_true == 0) & (y_pred == 0).sum()))

    return{"tp" : tp,
           "fp" : fp,
           "fn" : fn,
           "tn" : tn }

    #raise NotImplementedError


def precision_recall(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float]:
    """Return precision and recall for the positive class (label 1).

        precision = tp / (tp + fp): of the cases the model flagged, the share that are really positive
        recall    = tp / (tp + fn): of the really positive cases, the share the model found

    Args:
        y_true, y_pred: labels 0 or 1, shape (n,).

    Returns:
        A tuple (precision, recall). If a denominator is 0, that value is 0.0.

    Steps:
        1. Get the counts with confusion_counts(y_true, y_pred).
        2. Compute each fraction, returning 0.0 instead of dividing by zero.

    Example:
        >>> precision_recall(np.array([1, 1, 0, 0]), np.array([1, 0, 1, 0]))
        (0.5, 0.5)
    """
    counts =confusion_counts(y_true, y_pred)
    tp = counts["tp"]
    fp = counts["fp"]
    fn = counts["fn"]

    precision = tp / (tp + fp) if (tp + fp) != 0 else 0.0 
    recall = tp / (tp + fn) if  (tp + fn) != 0 else 0.0

    return(float(precision) ,
           float(recall)
           )
    #raise NotImplementedError


def classification_baselines(seed: int = 0) -> dict[str, float]:
    """Compare a baseline with a real classifier on the breast cancer data, by test accuracy.

    The baseline (DummyClassifier with strategy="most_frequent") always predicts the most common class
    ("benign"), which is already about 63% accurate.

    Args:
        seed: passed to split_train_test.

    Returns:
        {"dummy": test accuracy of the baseline, "logistic": test accuracy of logistic regression}.

    Steps:
        1. `X, y = load_breast_cancer(return_X_y=True)` and split with split_train_test.
        2. Models: `DummyClassifier(strategy="most_frequent")` and
           `make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))`.
        3. Fit each on the training part, predict the test part, score with `accuracy_score`.
    """
    #1
    X, y = load_breast_cancer(return_X_y=True)
    X_train ,X_test , y_train , y_test = split_train_test(X, y , seed )

    #2
    dummy = DummyClassifier(strategy="most_frequent")
    dummy.fit(X_train,y_train)
    dummy_predicts = dummy.predict(X_test)
    dummy_score = accuracy_score(y_test, dummy_predicts )

    #3
    logistic = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    logistic.fit(X_train,y_train)
    logistic_predicts = logistic.predict(X_test)
    logistic_score = accuracy_score(y_test, logistic_predicts)


    #raise NotImplementedError


def baseline_report(seed: int = 0) -> dict[str, float]:
    """Mini analysis: put all four baseline numbers in one dictionary, for your report.

    Returns:
        {"r2_dummy", "r2_linear", "acc_dummy", "acc_logistic"}: the values from regression_baselines and
        classification_baselines.

    Steps:
        1. Call regression_baselines(seed) and classification_baselines(seed).
        2. Copy their four values into a new dict with the keys above.
    """
    #1
    regression= regression_baselines(seed)
    classification = classification_baselines(seed)

    #2
    return {
        "r2_dummy" : regression["dummy"], 
        "r2_linear" : regression["linear"],
        "acc_dummy" : classification["dummy"] ,
        "acc_logistic" : classification["logistic"]

    }
    #raise NotImplementedError


# Stretch: same skills, less scaffolding


def inertia_for_each_k(X: np.ndarray, ks: list[int], seed: int = 0) -> list[float]:
    """Run k-means once for each number of clusters k in ks and return the inertia of each run.

    Inertia is the total squared distance from each point to its own centroid. It always falls as k grows;
    plot it against k and look for the "elbow".

    Args:
        X: points, shape (n, d).
        ks: the numbers of clusters to try, for example [1, 2, 3, 4, 5].
        seed: fixes k-means' random start.

    Returns:
        A list of floats, one inertia per k, in the same order as ks.

    Steps:
        1. For each k: `KMeans(n_clusters=k, n_init=10, random_state=seed).fit(X)`.
        2. Read the fitted model's `.inertia_` and keep it as a float.
    """
    results=[]
    for k in ks: 
        model = KMeans(n_clusters=k,n_init=10,random_state=seed)
        model.fit(X)

    results.append(float(model.inertia_))
    return results

    #raise NotImplementedError


def best_k_by_silhouette(X: np.ndarray, ks: list[int], seed: int = 0) -> int:
    """Return the number of clusters k (from ks) with the highest silhouette score.

    The silhouette is near 1 when points sit well inside their own cluster and far from the others.

    Args:
        X: points, shape (n, d).
        ks: the numbers of clusters to try (each at least 2).
        seed: fixes k-means' random start.

    Returns:
        The best k, as an int.

    Steps:
        1. For each k: labels = `KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(X)`.
        2. Score them with `silhouette_score(X, labels)`.
        3. Return the k with the largest score (`np.argmax` gives its position in the list).
    """
    scores=[]
    for k in ks: 
        labels = KMeans(n_clusters=k,n_init=10,random_state=seed).fit_predict(X)
        score = silhouette_score(X,labels)
        scores.append(score)
    best_index = np.argmax(scores)
    return int(ks[best_index])
        

    #raise NotImplementedError


# Challenge: open-ended, see exercises.md


def leakage_demo(seed: int = 0) -> dict[str, float]:
    """Show that data leakage makes pure noise look predictive.

    Data: 100 samples, 2,000 random features and random 0/1 labels, so no model can truly beat 0.5.
    Leaky: pick the 20 features most related to y using ALL the data, then cross-validate.
    Clean: put the feature selection inside a pipeline, so it is redone on each training fold only.

    Returns:
        {"leaky": mean 5-fold accuracy (well above 0.5), "clean": mean 5-fold accuracy (near 0.5)}.

    Steps:
        1. `rng = np.random.default_rng(seed)`; X = rng.normal(size=(100, 2000)); y = rng.integers(0, 2, 100).
        2. Leaky: `SelectKBest(f_classif, k=20).fit(X, y).transform(X)`, then `cross_val_score(LogisticRegression(max_iter=1000), ..., cv=5)`.
        3. Clean: `cross_val_score(make_pipeline(SelectKBest(f_classif, k=20), LogisticRegression(max_iter=1000)), X, y, cv=5)`.
        4. Return the two means as floats.
    """
    #1
    rng = np.random.default_rng(seed)
    X= rng.normal(size=(100,2000))
    y = rng.integers(0, 2, 100)

# 2
    selector = SelectKBest(score_func=f_classif, k=20)
    X_selected = selector.fit(X, y).transform(X)

    leaky_scores = cross_val_score(
        LogisticRegression(max_iter=1000),
        X_selected,
        y,
        cv=5
    )

    # 3
    pipeline = make_pipeline(
        SelectKBest(score_func=f_classif, k=20),
        LogisticRegression(max_iter=1000)
    )

    clean_scores = cross_val_score(
        pipeline,
        X,
        y,
        cv=5
    )

    return {
        "leaky": float(np.mean(leaky_scores)),
        "clean": float(np.mean(clean_scores))
    }
    
    selector = selector
    #raise NotImplementedError
