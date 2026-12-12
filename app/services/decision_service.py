"""
app/services/decision_service.py — Application Service for Replenishment Decisions.
Coordinates between the domain DecisionEngine, the ML Forecasting layer, and SQLite Audit Log.
"""

from pathlib import Path
from typing import Any
import logging
import numpy as np
import pandas as pd

from app.schemas.decision import ActionItemResponse, ActionQueueResponse, WhyBreakdown
from src.audit import log_recommendation
from src.data import load_observed
from src.features import build_features
from src.inventory.decision import (
    ActionType,
    DecisionEngine,
    DemandForecast,
    InventoryState,
)
from src.train import (
    DEFAULT_MODELS_DIR,
    _load_registry,
    load_model,
    predict_with_model,
)

logger = logging.getLogger(__name__)

# In-memory model cache to avoid re-reading joblib files from disk on every request
_MODEL_CACHE: dict[str, Any] = {}


class DecisionService:
    """Orchestrates daily replenishment decision queue generation."""

    SKU_CATALOG_DEFAULTS: dict[str, dict[str, Any]] = {
        "Milk": {"lead_time_days": 2.0, "lead_time_std": 0.5, "moq": 20, "pack_size": 6, "unit_price": 55.0, "unit_cost": 33.0},
        "Bread": {"lead_time_days": 1.0, "lead_time_std": 0.3, "moq": 15, "pack_size": 5, "unit_price": 40.0, "unit_cost": 24.0},
        "Eggs": {"lead_time_days": 3.0, "lead_time_std": 1.2, "moq": 50, "pack_size": 12, "unit_price": 72.0, "unit_cost": 43.0},
        "Yogurt": {"lead_time_days": 2.0, "lead_time_std": 0.5, "moq": 10, "pack_size": 4, "unit_price": 45.0, "unit_cost": 27.0},
        "Biscuits": {"lead_time_days": 4.0, "lead_time_std": 0.8, "moq": 30, "pack_size": 10, "unit_price": 30.0, "unit_cost": 18.0},
        "Rice": {"lead_time_days": 7.0, "lead_time_std": 1.5, "moq": 10, "pack_size": 5, "unit_price": 120.0, "unit_cost": 72.0},
        "Oil": {"lead_time_days": 5.0, "lead_time_std": 1.0, "moq": 12, "pack_size": 6, "unit_price": 160.0, "unit_cost": 96.0},
        "Tea": {"lead_time_days": 4.0, "lead_time_std": 0.5, "moq": 20, "pack_size": 5, "unit_price": 85.0, "unit_cost": 51.0},
        "Soap": {"lead_time_days": 6.0, "lead_time_std": 1.0, "moq": 24, "pack_size": 12, "unit_price": 35.0, "unit_cost": 21.0},
        "Sugar": {"lead_time_days": 5.0, "lead_time_std": 1.0, "moq": 20, "pack_size": 10, "unit_price": 48.0, "unit_cost": 28.8},
    }

    @classmethod
    def _load_forecast_model(
        cls,
        model_name: str = "censoring_aware",
        models_dir: Path | str = DEFAULT_MODELS_DIR,
    ) -> tuple[Any, str]:
        """Load requested model from cache or disk, returning (model, display_name)."""
        models_dir = Path(models_dir)
        if model_name not in _MODEL_CACHE:
            model = load_model(model_name, models_dir=models_dir)
            _MODEL_CACHE[model_name] = model
        else:
            model = _MODEL_CACHE[model_name]

        registry = _load_registry(models_dir)
        version = registry.get(model_name, {}).get("latest", "v3")

        name_map = {
            "censoring_aware": f"CensoringAwareModel {version}",
            "gradient_boost": f"GradientBoostingModel {version}",
            "random_forest": f"RandomForestModel {version}",
            "linear": f"LinearRegressionModel {version}",
            "ma14": f"MovingAverage14 {version}",
            "ma7": f"MovingAverage7 {version}",
            "naive": f"NaiveForecast {version}",
        }
        display_name = name_map.get(model_name, f"{model_name} {version}")
        return model, display_name

    @classmethod
    def get_action_queue(cls, model_name: str = "censoring_aware", retailer_id: int = 1) -> ActionQueueResponse:
        """
        Builds prioritized replenishment queue using deterministic DecisionEngine
        powered by trained ML forecasting models with empirical MA28 fallback.
        """
        df = load_observed()
        skus = sorted(df["product"].unique())

        # Attempt batch ML forecasting for all SKUs
        using_ml = False
        active_model_name = "MA28 Fallback"
        sku_predictions: dict[str, float] = {}

        try:
            model, active_model_name = cls._load_forecast_model(model_name)
            featured_df = build_features(df)
            latest_rows = featured_df.groupby("product", as_index=False).last()
            preds = predict_with_model(model, latest_rows)
            for product, pred_val in zip(latest_rows["product"].astype(str), preds):
                if not np.isnan(pred_val) and pred_val > 0.0:
                    sku_predictions[product] = float(pred_val)
            using_ml = True
        except Exception as exc:
            logger.warning(
                "ML model '%s' unavailable or prediction failed, using MA28 fallback: %s",
                model_name,
                exc,
            )
            active_model_name = "MA28 Fallback"

        actions: list[ActionItemResponse] = []
        total_stockout_exposure = 0.0
        total_excess_value = 0.0
        counts = {"critical": 0, "warning": 0, "overstock": 0, "healthy": 0}

        for sku in skus:
            meta = cls.SKU_CATALOG_DEFAULTS.get(str(sku), {
                "lead_time_days": 3.0, "lead_time_std": 0.5, "moq": 10, "pack_size": 5, "unit_price": 50.0, "unit_cost": 30.0
            })

            prod_df = df[df["product"] == sku].sort_values("date")
            on_hand = int(prod_df["opening_stock"].iloc[-1]) if not prod_df.empty else 20
            sales = prod_df["sales"].values

            # Daily dispersion (sigma_D) from historical observations
            daily_std = max(0.5, float(sales[-28:].std())) if len(sales) >= 7 else 1.5

            # Forecast point estimate: use trained model prediction if available, else MA28
            if using_ml and str(sku) in sku_predictions:
                daily_mean = max(0.1, round(sku_predictions[str(sku)], 2))
                sku_model_used = active_model_name
            else:
                daily_mean = max(0.5, float(sales[-28:].mean())) if len(sales) >= 7 else 5.0
                sku_model_used = "MA28 Fallback"

            forecast = DemandForecast(
                p10=round(max(0.0, daily_mean * 0.70), 2),
                p50=round(daily_mean, 2),
                p90=round(daily_mean * 1.35, 2),
                daily_run_rate=round(daily_mean, 2),
                daily_std=round(daily_std, 2),
            )

            state = InventoryState(
                sku=str(sku),
                on_hand=on_hand,
                on_order=0,
                in_transit=0,
                reserved=0,
                lead_time_days=float(meta["lead_time_days"]),
                lead_time_std=float(meta["lead_time_std"]),
                moq=int(meta["moq"]),
                pack_size=int(meta["pack_size"]),
                unit_cost=float(meta["unit_cost"]),
                unit_price=float(meta["unit_price"]),
            )

            contract = DecisionEngine.evaluate(state, forecast)

            # Classify operational risk status
            if contract.runway_days < 2.0 or contract.stockout_probability_pct >= 60.0:
                status = "critical"
                counts["critical"] += 1
            elif contract.runway_days > 25.0:
                status = "overstock"
                counts["overstock"] += 1
            elif contract.runway_days < 4.0 or contract.stockout_probability_pct >= 30.0:
                status = "warning"
                counts["warning"] += 1
            else:
                status = "healthy"
                counts["healthy"] += 1

            total_stockout_exposure += contract.financial_exposure_cost
            if status == "overstock":
                excess_units = max(0, contract.inventory_position - contract.target_stock)
                total_excess_value += excess_units * state.unit_cost

            # Persist to SQLite Audit Ledger
            decision_id = log_recommendation(
                sku=str(sku),
                forecast_p50=forecast.p50,
                forecast_p90=forecast.p90,
                inventory_position=contract.inventory_position,
                recommended_order=contract.recommended_order,
                reason=contract.reasoning_chain[0] if contract.reasoning_chain else "Replenishment evaluation",
                retailer_id=retailer_id,
            )

            recommendation_str = f"Buy {contract.recommended_order}" if contract.recommended_order > 0 else (
                "Reduce Order" if status == "overstock" else "Hold"
            )

            why = WhyBreakdown(
                p10_daily=forecast.p10,
                p50_daily=forecast.p50,
                p90_daily=forecast.p90,
                on_hand=state.on_hand,
                on_order=state.on_order,
                reserved=state.reserved,
                inventory_position=contract.inventory_position,
                lead_time_days=state.lead_time_days,
                lead_time_variance=f"±{state.lead_time_std:.1f}d",
                p50_ltd=contract.expected_lead_time_demand,
                p90_ltd=round(contract.expected_lead_time_demand * 1.35, 1),
                target_service_level="95%",
                moq=state.moq,
                case_pack=state.pack_size,
                model_used=sku_model_used,
                why_narrative="; ".join(contract.reasoning_chain[:2]),
                reasoning_chain=contract.reasoning_chain,
            )

            actions.append(
                ActionItemResponse(
                    decision_id=decision_id,
                    sku=str(sku),
                    status=status,
                    runway_days=contract.runway_days,
                    stockout_risk_pct=contract.stockout_probability_pct,
                    recommended_order=contract.recommended_order,
                    recommendation=recommendation_str,
                    potential_loss_7d=contract.financial_exposure_cost,
                    unit_price=state.unit_price,
                    why_breakdown=why,
                )
            )

        # Sort: critical first, then warning, then overstock, then healthy
        order_rank = {"critical": 0, "warning": 1, "overstock": 2, "healthy": 3}
        actions.sort(key=lambda a: (order_rank.get(a.status, 4), a.runway_days))

        return ActionQueueResponse(
            actions=actions,
            total_actions=len(actions),
            total_stockout_risk_exposure=round(total_stockout_exposure, 2),
            total_excess_inventory_value=round(total_excess_value, 2),
            critical_count=counts["critical"],
            warning_count=counts["warning"],
            overstock_count=counts["overstock"],
            healthy_count=counts["healthy"],
        )
