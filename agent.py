
import os
from dotenv import load_dotenv
from openai import OpenAI
from ddgs import DDGS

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

    def search_web(self, question):
        try:
            results = DDGS().text(
                question[:1000],
                max_results=5
            )

            if not results:
                return "No web search results found."

            context = []

            for item in results:
                context.append(
                    f"Title: {item.get('title', '')}\n"
                    f"Snippet: {item.get('body', '')}\n"
                    f"URL: {item.get('href', '')}"
                )

            return "\n\n".join(context)

        except Exception as e:
            return f"Web search unavailable: {e}"

    def __call__(self, question: str) -> str:
        web_context = self.search_web(question)

        response = self.client.chat.completions.create(
            model="openai/gpt-oss-20b",
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a research and reasoning agent. "
                        "Use the supplied web search results when relevant. "
                        "Verify facts using the available evidence. "
                        "Do not invent information or claim to have "
                        "watched videos or opened attachments. "
                        "Follow the requested answer format exactly. "
                        "Return only the final answer."
                    )
                },
                {
                    "role": "user",
                    "content": (
                        f"Question:\n{question}\n\n"
                        f"Web search results:\n{web_context}"
                    )
                }
            ],
            temperature=0
        )

        return response.choices[0].message.content.strip()
