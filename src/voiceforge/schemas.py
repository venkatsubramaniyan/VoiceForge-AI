
from typing import Literal
from pydantic import BaseModel


class CustomerIntent(BaseModel):
    intent: Literal[
        "track_order",
        "cancel_order",
        "refund_request",
        "other"
    ]
    order_id: str | None = None
