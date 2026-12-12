from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

from creditai_ml.schema import CATEGORIES

IncomeType = Literal["Working", "Commercial associate", "Pensioner", "State servant"]
Education = Literal["Secondary / secondary special", "Higher education", "Incomplete higher", "Lower secondary"]
Family = Literal["Married", "Single / not married", "Civil marriage", "Separated", "Widow"]


class ApplicantIn(BaseModel):
    applicant_id: int | None = Field(None, description="Existing applicant id, if any (excluded from its own neighbourhood)")
    gender: Literal["F", "M"] = Field(..., description="Audit only; never a model input")
    age_years: float = Field(..., ge=18, le=80)
    employment_years: float | None = Field(None, ge=0, le=60, description="null = no current employment (e.g. pensioner)")
    income_type: IncomeType
    education: Education
    family_status: Family
    children: int = Field(0, ge=0, le=12)
    region_rating: int = Field(2, ge=1, le=3)
    income_annual: float = Field(..., gt=0)
    credit_amount: float = Field(..., gt=0)
    goods_price: float | None = Field(None, gt=0)
    term_months: int = Field(..., ge=6, le=120)
    ext_source_1: float | None = Field(None, ge=0, le=1)
    ext_source_2: float | None = Field(None, ge=0, le=1)
    ext_source_3: float | None = Field(None, ge=0, le=1)
    device_id: str | None = None
    phone_hash: str | None = None
    address_hash: str | None = None
    co_borrower_id: int | None = None

    @field_validator("income_type")
    @classmethod
    def _known_income(cls, v: str) -> str:
        assert v in CATEGORIES["NAME_INCOME_TYPE"]
        return v


class TrainJobIn(BaseModel):
    n_trials: int = Field(40, ge=1, le=200)
    graph_method: Literal["graphsage", "pca"] = "graphsage"


class PromoteIn(BaseModel):
    by: str = "admin"
