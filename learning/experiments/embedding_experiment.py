
from azure.identity import (
    DefaultAzureCredential,
    get_bearer_token_provider,
)
from openai import OpenAI


# Our existing East US Azure OpenAI endpoint
endpoint = (
    "https://voiceforge-foundry-eastus-dev"
    ".openai.azure.com/openai/v1/"
)

# Obtain an Azure access token without using API keys
credential = DefaultAzureCredential()

token_provider = get_bearer_token_provider(
    credential,
    "https://cognitiveservices.azure.com/.default",
)

# Connect to Azure OpenAI
client = OpenAI(
    base_url=endpoint,
    api_key=token_provider,
)

# Sample insurance knowledge
text = "The insurance policy covers hospitalization expenses."

# Request an embedding from our deployed model
response = client.embeddings.create(
    model="text-embedding-3-large",
    input=text,
    dimensions=3072,
)

embedding = response.data[0].embedding

print("Input text:", text)
print("Embedding dimensions:", len(embedding))
print("First five values:", embedding[:5])
