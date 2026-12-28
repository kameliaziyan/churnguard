"""Input of each agent tool. Pydantic rejects wrong types, values out of range and extra fields."""

from pydantic import BaseModel, ConfigDict, Field

from app.services.drafts import ActionType


class ToolInput(BaseModel):
    model_config = ConfigDict(extra="forbid")


class HighRiskInput(ToolInput):
    limit: int = Field(5, ge=1, le=20, description="How many customers to return")
    min_risk: float = Field(0.6, ge=0, le=1, description="Lowest risk score to include. 0.6 and above is high risk")


class CustomerInput(ToolInput):
    customer_id: int = Field(gt=0, description="Numeric customer id")


class TrendsInput(CustomerInput):
    days: int = Field(30, ge=7, le=180, description="Length of the period, compared with the same period before it")


class SearchInput(ToolInput):
    query: str = Field(min_length=3, max_length=300, description="What to look for in the playbooks")


class DraftInput(CustomerInput):
    action_type: ActionType = Field(description="The retention action that fits the main cause of the risk")
