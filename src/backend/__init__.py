"""
Backend package: data preprocessing, CF, CBF, hybrid scoring, and evaluation
for the Retailrocket hybrid recommender.

This file only re-exports the pieces the frontend needs; it doesn't contain
any logic of its own. Everything still lives in the individual modules
(preprocessing.py, cf_model.py, cbf_model.py, hybrid.py, evaluate.py, main.py).
"""

from .main import build_pipeline, get_recommendations_for_user

__all__ = ["build_pipeline", "get_recommendations_for_user"]