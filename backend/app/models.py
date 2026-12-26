"""Pydantic data models for Twiggy Genie."""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any, Optional
from pydantic import BaseModel, EmailStr, Field


class DietType(str, Enum):
    VEG = "veg"
    JAIN = "jain"
    EGGETARIAN = "eggetarian"
    NONVEG = "nonveg"


class OrderStatus(str, Enum):
    PLACED = "PLACED"
    ACCEPTED = "ACCEPTED"
    PREPARING = "PREPARING"
    OUT_FOR_DELIVERY = "OUT_FOR_DELIVERY"
    DELIVERED = "DELIVERED"
    CANCELLED = "CANCELLED"


class EvalTokenRequest(BaseModel):
    diet: DietType = DietType.VEG
    allergens: list[str] = Field(default_factory=list)
    city: str = "Hyderabad"
    budget: float = Field(default=500.0, gt=0)


class EvalTokenResponse(BaseModel):
    token: str


class SignupRequest(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    email: EmailStr
    password: str = Field(min_length=6, max_length=128)
    city: str = Field(default="Hyderabad", min_length=1, max_length=80)
    diet: DietType = DietType.VEG
    allergens: list[str] = Field(default_factory=list)
    budget: float = Field(default=500.0, gt=0)


class LoginRequest(BaseModel):
    email: EmailStr
    password: str = Field(min_length=1)


class ProfileUpdateRequest(BaseModel):
    name: Optional[str] = Field(default=None, min_length=1, max_length=100)
    city: Optional[str] = Field(default=None, min_length=1, max_length=80)
    diet: Optional[DietType] = None
    allergens: Optional[list[str]] = None
    budget: Optional[float] = Field(default=None, gt=0)
    preferred_language: Optional[str] = None


class AuthResponse(BaseModel):
    token: str
    user: dict[str, Any]


class UserProfile(BaseModel):
    user_id: str
    diet: DietType = DietType.VEG
    allergens: list[str] = Field(default_factory=list)
    city: str = "Hyderabad"
    budget: float = 500.0
    lat: float = 17.4350
    lon: float = 78.3800
    preferred_language: str = "en"
    created_at: datetime


class CartItem(BaseModel):
    dish_id: str
    dish_name: str
    restaurant_id: str
    restaurant_name: str
    price: float
    quantity: int = Field(ge=1)
    diet: DietType
    allergens: list[str] = Field(default_factory=list)
    allergen_info_known: bool = True
    spice_level: str = "medium"


class ChatRequest(BaseModel):
    message: str = Field(min_length=1)
    session_id: Optional[str] = None
    language: Optional[str] = None  # "auto" or explicit language code
    high_value_confirmed: bool = False
    confirmation_id: Optional[str] = None


class CartMutationRequest(BaseModel):
    dish_id: str
    quantity: int = 1
    restaurant_id: Optional[str] = None


class ChatResponse(BaseModel):
    request_id: str = ""
    session_id: str
    reply: str
    detected_language: str
    response_language: str
    normalized_constraints: dict[str, Any] = Field(default_factory=dict)
    recommended_dishes: list[dict[str, Any]] = Field(default_factory=list)
    comparison_groups: list[dict[str, Any]] = Field(default_factory=list)
    tool_calls: list[dict[str, Any]] = Field(default_factory=list)
    cart: dict[str, Any] = Field(default_factory=dict)
    pending_confirmation: Optional[dict[str, Any]] = None
    requires_high_value_confirmation: bool = False
    safety_warnings: list[str] = Field(default_factory=list)


class TranscribeResponse(BaseModel):
    success: bool = True
    transcript: str
    raw_asr_transcript: str = ""
    normalized_transcript: str = ""
    translated_transcript: Optional[str] = None
    transcription_confidence: float = 0.0
    low_confidence: bool = False
    language: str
    model: str
    detected_language: str
    confidence: float
    model_used: str
    is_fallback: bool = False
    code_mixed_warning: Optional[str] = None
