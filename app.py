
import os
import gradio as gr
import requests
import pandas as pd

from agent import BasicAgent

DEFAULT_API_URL = "https://agents-course-unit4-scoring.hf.space"

def run_and_submit_all(username):
    if not username or not username.strip():
        return "Please enter your Hugging Face username.", None

    username = username.strip()

    # This must be the public Hugging Face Space containing your agent code.
    agent_code = os.getenv("AGENT_CODE_URL", "").strip()

    if not agent_code.startswith("https://huggingface.co/spaces/"):
        return (
            "AGENT_CODE_URL is missing or invalid. "
            "Set it to your public Hugging Face Space code URL.",
            None
        )

    try:
        agent = BasicAgent()
    except Exception as e:
        return f"Error initializing agent: {e}", None

    # Fetch evaluation questions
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

    # Run agent on every question
    for item in questions_data:
        task_id = item.get("task_id")
        question_text = item.get("question")

        if not task_id or question_text is None:
            continue

        try:
            submitted_answer = agent(question_text)

            answers_payload.append({
                "task_id": task_id,
                "submitted_answer": submitted_answer
            })

            results_log.append({
                "Task ID": task_id,
                "Question": question_text,
                "Submitted Answer": submitted_answer
            })

        except Exception as e:
            results_log.append({
                "Task ID": task_id,
                "Question": question_text,
                "Submitted Answer": f"AGENT ERROR: {e}"
            })

    if not answers_payload:
        return "The agent did not produce any answers.", pd.DataFrame(results_log)

    # Submit answers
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


# Gradio interface
with gr.Blocks() as demo:
    gr.Markdown("# Hugging Face Agent Evaluation Runner")

    gr.Markdown(
        "Enter your Hugging Face username and run the evaluation. "
        "The agent will answer the questions and submit the results."
    )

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

    demo.launch(
        server_name="0.0.0.0",
        server_port=port
    )
