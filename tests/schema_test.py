
from pydantic import ValidationError
from voiceforge.schemas import CustomerIntent

# Valid customer request
valid_request = CustomerIntent(
    intent="cancel_order",
    order_id="ORD123"
)

print("Valid:", valid_request.model_dump())

# Invalid customer request
try:
    invalid_request = CustomerIntent(
        intent="book_flight",
        order_id="ORD456"
    )
except ValidationError as error:
    print("Validation failed:")
    print(error)
