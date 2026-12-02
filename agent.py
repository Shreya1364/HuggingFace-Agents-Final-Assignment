import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

class BasicAgent:
    def __init__(self):
        api_key = os.getenv("GROQ_API_KEY")

        if not api_key:
            raise ValueError("GROQ_API_KEY is missing.")

        self.client = OpenAI(
            api_key=api_key,
            base_url="https://api.groq.com/openai/v1"
        )

    def __call__(self, question: str) -> str:
        response = self.client.chat.completions.create(
            model="openai/gpt-oss-20b",
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Solve the user's question carefully. "
                        "Give a concise, accurate final answer. "
                        "For calculations, verify the result. "
                        "For factual questions, do not invent information. "
                        "Return only the answer, without a 'FINAL ANSWER' label."
                    )
                },
                {"role": "user", "content": question}
            ],
            temperature=0
        )

        return response.choices[0].message.content.strip()