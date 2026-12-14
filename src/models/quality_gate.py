# ===============================
# quality_gate.py
# ===============================

# Minimum quality a model must reach on the hold-out test set.
# Single source of the thresholds used by:
#   - tests/test_model_performance.py   (CI test)
#   - scripts/promote_model_to_prod.py  (promotion to @production)
#
# Kept separate from model_config.py on purpose: model_config.py is a DVC
# dependency of training, so changing a threshold here does not retrain.

# ===============================

MAX_TEST_MAE = 0.60     # Cr (= 60 lakhs)
MAX_TEST_MAPE = 25.0    # % average error

# A new model may be at most this much worse (relative) than the current
# production model on MAE and MAPE and still be promoted (allows tiny retrain noise).
PROMOTION_TOLERANCE = 0.01   # 1 %
