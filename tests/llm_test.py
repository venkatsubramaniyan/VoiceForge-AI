
import os
from dotenv import load_dotenv
from openai import OpenAI
from voiceforge.schemas import CustomerIntent

load_dotenv()

client = OpenAI(
    api_key=os.getenv("AZURE_OPENAI_API_KEY"),
    base_url=os.getenv("AZURE_OPENAI_ENDPOINT"),
)

response = client.responses.parse(
    model=os.getenv("AZURE_OPENAI_DEPLOYMENT"),
    instructions=(
        "Extract the customer's intent and order ID. "
        "Use 'other' if the request does not match a supported intent. "
        "Do not invent an order ID."
    ),
    input="I want to cancel my order.",
    text_format=CustomerIntent,
)
result = response.output_parsed

print(result)
print("Intent:", result.intent)
print("Order ID:", result.order_id)

if result.intent == "cancel_order":
    if result.order_id is None:
        print("Assistant: Please provide your order ID.")
    else:
        print(f"Assistant: I can help with cancellation of order {result.order_id}.")


print(response.output_text)
