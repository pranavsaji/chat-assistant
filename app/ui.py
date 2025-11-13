# app/ui.py
import os
import httpx
import gradio as gr
from .config import settings


API_URL = "http://localhost:8000/ask"  # backend must run locally or container-internal


def ask_backend(question: str, provider: str):
    if not question.strip():
        return "Please enter a question."

    payload = {
        "question": question,
        "provider": provider,
    }

    try:
        with httpx.Client(timeout=20.0) as client:
            resp = client.post(API_URL, json=payload)
            resp.raise_for_status()
            return resp.json().get("answer", "No answer returned.")
    except Exception as e:
        return f"Error: {str(e)}"


def build_ui():
    with gr.Blocks(title="Member QA System") as demo:
        gr.Markdown("# 🧠 Member Question Answering System\nAsk natural questions about members.")

        provider = gr.Dropdown(
            ["groq", "openai"],
            value=settings.LLM_PROVIDER,
            label="Select LLM Provider"
        )

        chatbot = gr.Chatbot(height=400)

        question_box = gr.Textbox(
            placeholder="Ask a question…",
            label="Your Question",
        )

        def user_asks(message, chat_history, provider):
            answer = ask_backend(message, provider)
            chat_history.append((message, answer))
            return "", chat_history

        question_box.submit(
            user_asks,
            inputs=[question_box, chatbot, provider],
            outputs=[question_box, chatbot],
        )

    return demo


def start_ui():
    demo = build_ui()
    demo.launch(
        server_name="0.0.0.0",
        server_port=settings.GRADIO_PORT,
        share=False
    )


if __name__ == "__main__":
    start_ui()
