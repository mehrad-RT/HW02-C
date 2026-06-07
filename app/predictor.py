from __future__ import annotations

from typing import Iterable, List
import numpy as np 
import pandas as pd
from fastapi import HTTPException, status

from . import config
from .schemas import ListingFeatures, PredictionResponse


def records_to_dataframe(records: Iterable[ListingFeatures]) -> pd.DataFrame:
    """Convert validated API payloads into the exact DataFrame expected by the model."""
    rows = [record.model_dump() for record in records]
    df = pd.DataFrame(rows)

    
    leaked_fields = [f for f in config.FORBIDDEN_FIELDS if f in df.columns]
    if leaked_fields:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "message": "Forbidden leakage fields detected in request.",
                "forbidden_fields": leaked_fields,
            },
        )
    
    
    if "host_is_superhost" in df.columns:
        df = df.rename(columns={"host_is_superhost": "is_superhost"})
        
    
    missing_cols = [c for c in config.EXPECTED_FEATURE_COLUMNS if c not in df.columns]
    if missing_cols:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "message": "Missing required feature fields.",
                "missing_fields": missing_cols,
            },
        )

    return df[config.EXPECTED_FEATURE_COLUMNS]


def predict_records(model, records: List[ListingFeatures]) -> List[PredictionResponse]:
    """Run model prediction and return API responses."""
    X = records_to_dataframe(records)

    # Get probability using predict_proba if available
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)[:, 1]
    elif hasattr(model, "decision_function"):
        raw = model.decision_function(X)
        proba = 1 / (1 + np.exp(-raw))
    else:
        proba = model.predict(X).astype(float)

    # Apply threshold to get binary predictions
    predictions = (proba >= config.PREDICTION_THRESHOLD).astype(int)

    # Build one PredictionResponse per record
    results: List[PredictionResponse] = []
    for pred, prob in zip(predictions, proba):
        results.append(
            PredictionResponse(
                prediction=int(pred),
                prediction_label=config.POSITIVE_LABEL if pred == 1 else config.NEGATIVE_LABEL,
                probability=float(round(prob, 6)),
                threshold=config.PREDICTION_THRESHOLD,
            )
        )

    return results