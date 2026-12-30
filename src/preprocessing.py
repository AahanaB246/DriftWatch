def convert_categorical_to_string(X):
    """
    Convert categorical features to strings and
    replace missing values with 'Missing'.
    """
    return X.astype("string").fillna("Missing").astype(str)
