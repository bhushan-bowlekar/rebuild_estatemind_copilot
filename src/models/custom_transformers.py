# ===============================
# custom_transformers.py
# ===============================

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import KNNImputer
from sklearn.preprocessing import StandardScaler, MultiLabelBinarizer, OrdinalEncoder
from sklearn.utils.validation import check_is_fitted


class MultiLabelBinarizerTransformer(BaseEstimator, TransformerMixin):
    """Custom transformer to apply MultiLabelBinarizer to specified columns."""
    def __init__(self, columns=None):
        """columns: columns to binarize (each value is a ', ' separated list); None = all input columns."""
        self.columns = columns

    def fit(self, X, y=None):
        """Fit the MultiLabelBinarizer for each specified column."""
        X_df = self._to_df(X)

        # if columns not provided, use input columns
        self.columns_ = self.columns if self.columns is not None else X_df.columns.tolist()

        self.mlbs_ = {}
        for col in self.columns_:
            mlb = MultiLabelBinarizer()
            values = X_df[col].fillna("").astype(str).str.split(", ")
            mlb.fit(values)
            self.mlbs_[col] = mlb

        self.fitted_ = True
        return self

    def _to_df(self, X):
        """Convert input to DataFrame if it's not already one."""
        if isinstance(X, pd.DataFrame):
            return X

        # if ndarray -> create DF using fitted columns
        if not hasattr(self, "columns_"):
            raise ValueError("Got ndarray but columns_ not set. Call fit with DataFrame.")
        return pd.DataFrame(X, columns=self.columns_)

    def transform(self, X):
        """Transform the specified columns using the fitted MultiLabelBinarizer."""
        check_is_fitted(self, attributes=["fitted_"])

        X_df = self._to_df(X).copy()

        for col in self.columns_:
            mlb = self.mlbs_[col]
            split_vals = X_df[col].fillna("").astype(str).str.split(", ")
            arr = mlb.transform(split_vals)

            new_cols = [f"{col}__{c}" for c in mlb.classes_]
            arr_df = pd.DataFrame(arr, columns=new_cols, index=X_df.index)

            X_df = X_df.drop(columns=[col]).join(arr_df)

        return X_df




class FrequencyThresholdCategoriesTransformer(BaseEstimator, TransformerMixin):
    """Custom transformer to replace infrequent categories in categorical columns with a specified label."""
    def __init__(self, thresholds=None, default_threshold=20, other_label="__other__"):
        """
        thresholds: {column: min count}; other columns use default_threshold.
        Categories seen fewer times than that in training are replaced with other_label.
        """
        self.thresholds = thresholds or {}
        self.default_threshold = default_threshold
        self.other_label = other_label

    def _to_df(self, X):
        """Convert input to DataFrame if it's not already one."""
        # if already df, keep
        if isinstance(X, pd.DataFrame):
            return X

        # otherwise wrap into df using stored columns
        return pd.DataFrame(X, columns=self.columns_)

    def fit(self, X, y=None):
        """Fit the transformer by determining valid categories based on frequency thresholds."""
        # force dataframe
        if isinstance(X, pd.DataFrame):
            self.columns_ = X.columns.tolist()
        else:
            # if fit is called with numpy, columns must already exist (rare)
            if not hasattr(self, "columns_"):
                raise ValueError("FrequencyThresholdCategoriesTransformer.fit got ndarray but columns_ not set.")

        X_df = self._to_df(X)


        self.valid_categories_ = {}
        for col in self.columns_:
            min_count = self.thresholds.get(col, self.default_threshold)
            counts = X_df[col].value_counts(dropna=True)
            self.valid_categories_[col] = set(counts[counts >= min_count].index)

        self.fitted_ = True
        return self

    def transform(self, X):
        """Transform the specified columns by replacing infrequent categories with the 'other' label."""
        check_is_fitted(self, attributes=["fitted_"])

        X_df = self._to_df(X).copy()

        for col in self.columns_:
            valid = self.valid_categories_[col]
            X_df[col] = X_df[col].where(
                X_df[col].isna() | X_df[col].isin(valid),
                other=self.other_label
            )
        return X_df



class MissingIndicatorAdder(BaseEstimator, TransformerMixin):
    """Custom transformer to add a missing value indicator for a specified column."""
    def __init__(self, column):
        """column: column that gets a 0/1 'is missing' indicator."""
        self.column = column

    def fit(self, X, y=None):
        """Fit the transformer and store the feature names."""
        self.feature_names_in_ = X.columns.tolist()
        self.fitted_ = True
        return self

    def transform(self, X):
        """Transform the DataFrame by adding a missing value indicator for the specified column."""
        check_is_fitted(self, attributes=["fitted_"])

        X = X.copy()
        X[f"{self.column}_missing"] = X[self.column].isna().astype(int)
        return X


class ImputeAndScaleAmenity(BaseEstimator, TransformerMixin):
    """Custom transformer to impute and scale the 'assigned_amenities_score' column."""
    def __init__(self, column='assigned_amenities_score', n_neighbors=5):
        """column: amenity score column; missing values are filled by a KNNImputer (n_neighbors), then StandardScaler."""

        self.column = column
        self.n_neighbors = n_neighbors
        self.imputer = KNNImputer(n_neighbors=n_neighbors)
        self.scaler = StandardScaler()

    def fit(self, X, y=None):
        """Fit the imputer and scaler on the specified column."""
        self.imputer.fit(X[[self.column]])
        imputed = self.imputer.transform(X[[self.column]])
        self.scaler.fit(imputed)

        self.fitted_ = True
        return self

    def transform(self, X):
        """Transform the DataFrame by imputing and scaling the specified column."""
        check_is_fitted(self, attributes=["fitted_"])

        X = X.copy()
        imputed = self.imputer.transform(X[[self.column]])
        X[self.column] = self.scaler.transform(imputed)
        return X


class ConstructionOrdinalEncoder(BaseEstimator, TransformerMixin):
    """Custom transformer to encode the 'construction' column with ordinal values."""
    def __init__(self, column='construction', categories=None):
        """column: construction column; categories: its order for the OrdinalEncoder (unknown values -> -1)."""

        self.column = column
        self.categories = categories
        self.encoder = OrdinalEncoder(
            categories=self.categories,
            handle_unknown='use_encoded_value',
            unknown_value=-1
        )

    def _make_string(self, s: pd.Series) -> pd.Series:
        """Convert a pandas Series to string type, handling missing values and whitespace."""
        s = s.copy()
        s = s.replace({None: np.nan})
        s = s.astype("string")  # pandas string dtype
        s = s.fillna("missing").str.strip().str.lower()
        s = s.replace("", "missing")
        return s

    def fit(self, X, y=None):
        """Fit the ordinal encoder on the specified column after converting it to string type."""
        X = X.copy()
        X[self.column] = self._make_string(X[self.column])
        self.encoder.fit(X[[self.column]])
        self.fitted_ = True
        return self

    def transform(self, X):
        """Transform the specified column using the fitted ordinal encoder."""
        check_is_fitted(self, attributes=["fitted_"])

        X = X.copy()
        X[self.column] = self._make_string(X[self.column])
        X[self.column] = self.encoder.transform(X[[self.column]])
        return X



class CategoryCleaner(BaseEstimator, TransformerMixin):
    """Transformer to clean categorical string columns by normalizing whitespace, special characters, and case."""
    def __init__(self, cols=None):
        """cols: text columns to clean; None = all object-type columns."""
        self.cols = cols

    def fit(self, X, y=None):
        """Fit the transformer by determining which columns to clean. If no columns are specified, it will clean all object-type columns."""
        if self.cols is None:
            self.cols = [c for c, dt in X.dtypes.items() if dt == "object"]

        self.fitted_ = True
        return self

    def transform(self, X):
        """Transform the specified columns by cleaning the string values."""
        check_is_fitted(self, attributes=["fitted_"])

        X = X.copy()
        for c in self.cols:
            s = X[c].fillna("missing").astype(str).str.strip().str.lower()
            s = s.str.replace(r"[ \/\-]+", "_", regex=True)
            s = s.str.replace(r"[^0-9a-z_]", "", regex=True)
            s = s.str.replace(r"_+", "_", regex=True).str.strip("_")
            X[c] = s.replace("", "missing")
        return X




