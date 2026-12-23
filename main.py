"""Interactive Agentic RAG application."""

import sys

from app.config import CONFIG_PATH
from src.AgenticRag.agent.graph import build_graph
from src.AgenticRag.logger import Logger
from src.AgenticRag.pipelines.ingestion_pipeline import run_ingestion


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    print("\n===== AGENTIC RAG SYSTEM =====")
    print("Checking documents...")
    run_ingestion(CONFIG_PATH)

    print("Starting the agent...")
    agent = build_graph(CONFIG_PATH)

    while True:
        try:
            question = input("\nAsk a question (exit to quit): ").strip()
        except EOFError:
            break

        if question.lower() == "exit":
            print("Goodbye.")
            break

        if not question:
            continue

        result = agent.invoke(
            {
                "question": question,
                "documents": [],
                "answer": "",
                "retries": 0,
                "context_sufficient": False,
                "web_context_sufficient": False,
            }
        )

        print("\n===== FINAL ANSWER =====")
        print(result.get("answer", "No answer was generated."))

        documents = result.get("documents", [])
        if documents:
            print("\n===== SOURCES =====")
            for document in documents:
                print(document.metadata.get("source", "Unknown"))


if __name__ == "__main__":
    try:
        main()
    except Exception:
        Logger.exception("Application failed")
        raise
