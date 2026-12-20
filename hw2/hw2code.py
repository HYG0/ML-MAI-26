"""Бинарное дерево классификации с числовыми и категориальными признаками."""

from numbers import Integral, Real

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_is_fitted


def find_best_split(feature_vector, target_vector):
    """Вернуть пороги, значения Q, лучший порог и максимум Q.

    Q — взятая со знаком минус взвешенная нечистота Джини потомков.
    Влево направляем x < threshold. У константы нет допустимого порога.
    """
    x = np.asarray(feature_vector, dtype=float)
    y = np.asarray(target_vector)
    if x.ndim != 1 or y.shape != x.shape:
        raise ValueError("Нужны два одномерных вектора одинаковой длины")
    if not np.isfinite(x).all() or not ((y == 0) | (y == 1)).all():
        raise ValueError("Ожидаются конечные значения признака и метки 0/1")

    order = np.argsort(x, kind="stable")
    x = x[order]
    # Разделить группу одинаковых значений одним порогом невозможно.
    left = np.flatnonzero(x[:-1] < x[1:]) + 1
    if not left.size:
        return np.empty(0), np.empty(0), None, None
    right = len(x) - left
    lo, hi = x[left - 1], x[left]
    thresholds = lo / 2 + hi / 2
    # Для соседних float середина может округлиться к нижней границе.
    thresholds = np.where(thresholds > lo, thresholds, hi)

    positives = np.cumsum(y[order], dtype=float)
    pos_l = positives[left - 1]
    pos_r = positives[-1] - pos_l
    # n * H = 2 * n_1 * n_0 / n. Вычисляем все пороги одновременно.
    ginis = -2 * (pos_l * (left - pos_l) / left
                  + pos_r * (right - pos_r) / right) / len(x)
    best = np.flatnonzero(ginis >= ginis.max() - 1e-15)[0]
    return thresholds, ginis, thresholds[best], ginis[best]


def _sample_limit(value, n, minimum):
    """Перевод доли от размера всей обучающей выборки в число строк."""
    if value is None:
        return minimum
    if isinstance(value, Integral) and value >= minimum:
        return int(value)
    if isinstance(value, Real) and not isinstance(value, Integral) and 0 < value <= 1:
        return max(minimum, int(np.ceil(value * n)))
    raise ValueError(f"Ожидается целое число от {minimum} или доля из (0, 1]")


class DecisionTree(ClassifierMixin, BaseEstimator):
    """Жадное дерево для двух классов. Глубина корня равна нулю."""

    def __init__(self, feature_types, max_depth=None, min_samples_split=None, min_samples_leaf=None):
        self.feature_types = feature_types
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf

    @staticmethod
    def _rank_categories(column, y):
        # Оценки зависят только от обучающих объектов текущего узла.
        categories, codes, counts = np.unique(column, return_inverse=True, return_counts=True)
        rates = np.bincount(codes, weights=y) / counts
        order = np.argsort(rates, kind="stable")
        ranks = np.empty_like(order)
        ranks[order] = np.arange(len(order))
        return ranks[codes], categories[order]

    def _fit_node(self, sub_X, sub_y, node, depth=0):
        n = len(sub_y)
        positives = int(sub_y.sum())
        node["n_samples"] = n
        if (positives in (0, n) or n < self._min_split or n < 2 * self._min_leaf
                or (self.max_depth is not None and depth >= self.max_depth)):
            node.update({"type": "terminal", "class": self.classes_[int(2 * positives > n)]})
            return

        best_score = -np.inf
        best_feature = None
        for j, kind in enumerate(self.feature_types):
            column = sub_X[:, j]
            if np.all(column == column[0]):
                continue
            if kind == "categorical":
                values, categories = self._rank_categories(column, sub_y)
            else:
                values = column.astype(float, copy=False)

            thresholds, scores, threshold, score = find_best_split(values, sub_y)
            if threshold is None:
                continue
            if self._min_leaf > 1:
                # Отбираем допустимые пороги ДО максимизации критерия.
                k = self._min_leaf
                bounds = np.partition(values, (k - 1, n - k))
                valid = (thresholds > bounds[k - 1]) & (thresholds <= bounds[n - k])
                if not valid.any():
                    continue
                candidates = np.flatnonzero(valid)
                allowed_scores = scores[candidates]
                best = candidates[np.flatnonzero(allowed_scores >= allowed_scores.max() - 1e-15)[0]]
                threshold, score = thresholds[best], scores[best]
            if score > best_score + 1e-15:
                best_feature, best_score = j, score
                left = values < threshold
                if kind == "real":
                    rule = {"threshold": threshold}
                else:
                    left_categories = categories[np.arange(len(categories)) < threshold]
                    rule = {"categories_split": frozenset(left_categories)}

        if best_feature is None:
            node.update({"type": "terminal", "class": self.classes_[int(2 * positives > n)]})
            return
        node.update(type="nonterminal", feature_split=best_feature, **rule)
        node["left_child"], node["right_child"] = {}, {}
        self._fit_node(sub_X[left], sub_y[left], node["left_child"], depth + 1)
        self._fit_node(sub_X[~left], sub_y[~left], node["right_child"], depth + 1)

    def _predict_node(self, x, node):
        while node["type"] != "terminal":
            value = x[node["feature_split"]]
            if "threshold" in node:
                go_left = float(value) < node["threshold"]
            else:
                # Новая категория не принадлежит выученному левому множеству.
                go_left = value in node["categories_split"]
            node = node["left_child"] if go_left else node["right_child"]
        return node["class"]

    def fit(self, X, y):
        X, y = np.asarray(X), np.asarray(y)
        if X.ndim != 2 or not len(X) or y.shape != (len(X),):
            raise ValueError("Ожидаются непустая матрица X и вектор y той же длины")
        if len(self.feature_types) != X.shape[1] or any(
                t not in ("real", "categorical") for t in self.feature_types):
            raise ValueError("Задайте тип real или categorical для каждого столбца")
        if self.max_depth is not None and (not isinstance(self.max_depth, Integral)
                                           or self.max_depth < 1):
            raise ValueError("max_depth должен быть положительным целым")
        self.classes_, encoded = np.unique(y, return_inverse=True)
        if len(self.classes_) > 2:
            raise ValueError("Реализована только бинарная классификация")
        self._min_leaf = _sample_limit(self.min_samples_leaf, len(y), 1)
        self._min_split = _sample_limit(self.min_samples_split, len(y), 2)
        self.n_features_in_ = X.shape[1]
        self._tree = {}
        self._fit_node(X, encoded, self._tree)
        return self

    def predict(self, X):
        check_is_fitted(self, "classes_")
        X = np.asarray(X)
        if X.ndim != 2 or X.shape[1] != self.n_features_in_:
            raise ValueError("Число признаков отличается от обучающей выборки")
        return np.asarray([self._predict_node(row, self._tree) for row in X])

    def get_depth(self):
        check_is_fitted(self, "classes_")

        def depth(node):
            if node["type"] == "terminal":
                return 0
            return 1 + max(depth(node["left_child"]), depth(node["right_child"]))

        return depth(self._tree)

