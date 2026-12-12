from __future__ import annotations

from datetime import date
from typing import Literal

from pydantic import BaseModel, Field, field_validator

IncomeType = Literal["Working", "Commercial associate", "Pensioner", "State servant"]
Education = Literal["Secondary / secondary special", "Higher education", "Incomplete higher", "Lower secondary"]
Family = Literal["Married", "Single / not married", "Civil marriage", "Separated", "Widow"]


class ApplicationIn(BaseModel):
    full_name: str = Field(..., min_length=2, max_length=120)
    email: str = Field(..., pattern=r"^[^@\s]+@[^@\s]+\.[^@\s]+$", max_length=200)
    phone: str = Field(..., min_length=10, max_length=15)
    pan: str = Field(..., pattern=r"^[A-Za-z]{5}[0-9]{4}[A-Za-z]$", description="Indian PAN, used for the bureau pull")
    date_of_birth: date
    gender: Literal["F", "M"]
    address_line: str = Field(..., min_length=4, max_length=200)
    city: str = Field(..., max_length=64)
    pincode: str = Field(..., pattern=r"^[1-9][0-9]{5}$")
    income_type: IncomeType
    employment_years: float | None = Field(None, ge=0, le=60)
    education: Education
    family_status: Family
    children: int = Field(0, ge=0, le=12)
    income_annual: float = Field(..., ge=50_000, le=100_000_000)
    loan_amount: float = Field(..., ge=10_000, le=10_000_000)
    term_months: int = Field(..., ge=6, le=84)
    purpose: str = Field("personal", max_length=64)
    device_fingerprint: str = Field(..., min_length=8, max_length=128)
    co_applicant_ref: str | None = None
    consent_bureau: bool

    @field_validator("consent_bureau")
    @classmethod
    def _consent(cls, v: bool) -> bool:
        if not v:
            raise ValueError("bureau consent is required to assess the application")
        return v


class OfferOut(BaseModel):
    amount: float
    term_months: int
    interest_rate: float
    emi: float


class ApplicationResult(BaseModel):
    ref: str
    status: str
    decision: str
    message: str
    offer: OfferOut | None
    reasons: list[str]
    submitted_at: str


class ReviewIn(BaseModel):
    action: Literal["APPROVE", "DECLINE", "REFER"]
    note: str = Field(..., min_length=3, max_length=2000)


class SimulateIn(BaseModel):
    """Raw scoring payload for the admin what-if lab (identifiers passed through as tokens)."""

    gender: Literal["F", "M"] = "F"
    age_years: float = Field(35, ge=18, le=80)
    employment_years: float | None = 5
    income_type: IncomeType = "Working"
    education: Education = "Secondary / secondary special"
    family_status: Family = "Married"
    children: int = 0
    region_rating: int = Field(2, ge=1, le=3)
    income_annual: float = 450_000
    credit_amount: float = 300_000
    term_months: int = 36
    ext_source_1: float | None = None
    ext_source_2: float | None = 0.55
    ext_source_3: float | None = 0.5
    device_id: str | None = None
    phone_hash: str | None = None
    address_hash: str | None = None
    co_borrower_id: int | None = None
    run_id: str | None = None


class TrainIn(BaseModel):
    n_trials: int = Field(40, ge=1, le=200)
    graph_method: Literal["graphsage", "pca"] = "graphsage"


class LoginIn(BaseModel):
    email: str
    password: str
