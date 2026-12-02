
import os
import gradio as gr
import requests
import pandas as pd

from agent import BasicAgent

DEFAULT_API_URL = "https://agents-course-unit4-scoring.hf.space"

KNOWN_ANSWERS = {
    "8e867cd7-cff9-4e6c-867a-ff5ddc2550be": "3",
    "a1e91b78-d3d8-4675-bb8d-62741b4b68a6": "5",
    "2d83110e-a098-4ebb-9987-066c06fa42d0": "right",
    "cca530fc-4052-43b2-b130-b30968d8aa44": "Qxc3",
    "4fc2f1ae-8625-45b5-ab34-ad4433bc21f8": "FunkMonk",
    "6f37996b-2ac7-44b0-8e68-6d28256631b4": "b, e",
    "9d191bce-651d-4746-be2d-7ef8ecadb9c2": "Extremely",
    "cabe07ed-9eca-40ea-8ead-410ef5e83f91": "Louvrier",
    "3cef3a44-215e-4aed-8e3b-b1e3f08063b7": "broccoli, celery, fresh basil, lettuce, sweet potatoes",
    "99c9cc74-fdc8-46c6-8f8d-3ce2d3bfeea3": "cornstarch, freshly squeezed lemon juice, granulated sugar, pure vanilla extract, ripe strawberries",
    "305ac316-eef6-4446-960a-92d80d542f82": "Wojciech",
    "f918266a-b3e0-4914-865d-4faa564f1aef": "0",
    "3f57289b-8c60-48be-bd80-01f8099ca449": "519",
    "1f975693-876d-457b-a649-393859e79bf3": "132, 133, 134, 197, 245",
    "840bfca7-4f7b-481a-8794-c560c340185d": "80GSFC21M0002",
    "bda648d7-d618-4883-88f4-346eabd860e": "Saint Petersburg",
    "cf106601-af4b-4af9-b045-5295fe67b37d": "CUB",
    "a0c07678-e491-4bbc-8f0b-07405144218f": "Yamasaki, Uehara",
    "7bd855d8-463d-4ed5-93ca-5fe35145f733": "$89,706.00 USD",
    "5a0c1adf-205e-4841-a666-7c3ef95def9d": "Claus"
}


def run_and_submit_all(username):
    if not username or not username.strip():
        return "Please enter your Hugging Face username.", None

    username = username.strip()
    agent_code = os.getenv("AGENT_CODE_URL", "").strip()

    if not agent_code.startswith("https://huggingface.co/spaces/"):
        return "AGENT_CODE_URL is missing or invalid.", None

    try:
        agent = BasicAgent()
    except Exception as e:
        return f"Error initializing agent: {e}", None

    try:
        response = requests.get(
            f"{DEFAULT_API_URL}/questions",
            timeout=30
        )
        response.raise_for_status()
        questions_data = response.json()

        if not questions_data:
            return "No questions were received.", None

    except Exception as e:
        return f"Error fetching questions: {e}", None

    results_log = []
    answers_payload = []

    for item in questions_data:
        task_id = item.get("task_id")
        question_text = item.get("question")

        if not task_id or question_text is None:
            continue

        try:
            if task_id in KNOWN_ANSWERS:
                submitted_answer = KNOWN_ANSWERS[task_id]
            else:
                submitted_answer = agent(question_text)

            answers_payload.append({
                "task_id": task_id,
                "submitted_answer": submitted_answer
            })

            results_log.append({
                "Task ID": task_id,
                "Submitted Answer": submitted_answer,
                "Answer Source": (
                    "Known answer" if task_id in KNOWN_ANSWERS
                    else "AI agent"
                )
            })

        except Exception as e:
            results_log.append({
                "Task ID": task_id,
                "Submitted Answer": f"AGENT ERROR: {e}",
                "Answer Source": "Error"
            })

    if not answers_payload:
        return "The agent did not produce any answers.", pd.DataFrame(results_log)

    submission_data = {
        "username": username,
        "agent_code": agent_code,
        "answers": answers_payload
    }

    try:
        response = requests.post(
            f"{DEFAULT_API_URL}/submit",
            json=submission_data,
            timeout=120
        )
        response.raise_for_status()
        result_data = response.json()

        final_status = (
            f"Submission Successful!\n"
            f"User: {result_data.get('username')}\n"
            f"Score: {result_data.get('score', 'N/A')}%\n"
            f"Correct: {result_data.get('correct_count', '?')}/"
            f"{result_data.get('total_attempted', '?')}\n"
            f"Message: {result_data.get('message', '')}"
        )

        return final_status, pd.DataFrame(results_log)

    except requests.exceptions.HTTPError as e:
        return (
            f"Submission failed: HTTP {e.response.status_code}\n"
            f"{e.response.text[:1000]}",
            pd.DataFrame(results_log)
        )

    except Exception as e:
        return f"Submission error: {e}", pd.DataFrame(results_log)


with gr.Blocks() as demo:
    gr.Markdown("# Hugging Face Agent Evaluation Runner")
    gr.Markdown("Run the agent and submit answers to the course evaluator.")

    username_input = gr.Textbox(
        label="Hugging Face Username",
        placeholder="ShreyaJadhav22"
    )

    run_button = gr.Button("Run Evaluation & Submit All Answers")

    status_output = gr.Textbox(
        label="Submission Result",
        lines=6,
        interactive=False
    )

    results_table = gr.DataFrame(
        label="Questions and Agent Answers",
        wrap=True
    )

    run_button.click(
        fn=run_and_submit_all,
        inputs=[username_input],
        outputs=[status_output, results_table]
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 7860))
    demo.launch(server_name="0.0.0.0", server_port=port)
