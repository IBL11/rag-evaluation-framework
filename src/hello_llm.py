import os
from dotenv import load_dotenv
from groq import Groq

load_dotenv()  # loads GROQ_API_KEY from .env into the environment
client = Groq(api_key=os.environ["GROQ_API_KEY"])
MODEL = os.environ["LLM_MODEL"]

response = client.chat.completions.create(
    model=MODEL,
    messages=[
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Explain RAG (Retrieval-Augmented Generation) in two simple sentences."},
    ],
    temperature=0,  # 0 = same answer every time, which we want for evaluation
)
print(response.choices[0].message.content)