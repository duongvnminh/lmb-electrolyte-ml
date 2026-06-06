# Random Forest hyperparameters (Supplementary Table 6)
# Values in parentheses correspond to the Aurbach method.

RF_PARAMS_CYCLE = {
    "n_estimators":     100,
    "max_depth":        20,
    "min_samples_leaf": 1,
    "criterion":        "absolute_error",
    "random_state":     7,
    "n_jobs":           -1,
}

RF_PARAMS_AURBACH = {
    "n_estimators":     120,
    "max_depth":        14,
    "min_samples_leaf": 1,
    "criterion":        "absolute_error",
    "random_state":     7,
    "n_jobs":           -1,
}

# Input features (order must match the dataset columns)
FEATURE_COLS = ["Li", "aO", "aF", "sC", "sO", "sF", "pi", "boiling"]

# 80/20 train/test split
TRAIN_TEST_SPLIT  = 0.80
RANDOM_STATE_SPLIT = 7
