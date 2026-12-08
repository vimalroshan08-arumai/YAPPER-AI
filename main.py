from dotenv import load_dotenv
from langchain_cloudflare import CloudflareAISearchRetriever

load_dotenv()


retriever = CloudflareAISearchRetriever()
response = retriever.invoke("what is the capital of india?")
print(response)