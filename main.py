"""CLI туристичного асистента: запуск, відновлення, RAG і HITL."""
import argparse
import json
from pathlib import Path

from config import DB_PATH
from knowledge import index_knowledge_base
from persistence import (
    start_session, resume_session, inspect_session, update_session, submit_approval,
)
from plan_execute import build_plan_execute_graph
from react_agent import build_react_graph, run_react


def print_json(data):
    print(json.dumps(data, ensure_ascii=False, indent=2, default=str))


def main():
    parser = argparse.ArgumentParser(description="Travel Planner — навчальний AI-агент")
    parser.add_argument("--db", type=Path, default=DB_PATH)
    commands = parser.add_subparsers(dest="command", required=True)
    react = commands.add_parser("react", help="Окремий ReAct без виконання бронювання")
    react.add_argument("--query", required=True)
    for name in ("start", "run", "resume", "inspect", "update", "approve", "reject"):
        sub = commands.add_parser(name)
        sub.add_argument("--thread-id", required=True)
        if name in ("start", "run", "update"):
            sub.add_argument("--query", required=True)
        if name == "start":
            sub.add_argument("--pause-after", choices=["planner", "executor", "replanner"])
    commands.add_parser("index", help="Індексувати 12 документів ChromaDB")
    commands.add_parser("graphs", help="Експортувати Mermaid-графи")
    args = parser.parse_args()

    try:
        if args.command == "index":
            print_json(index_knowledge_base())
            return
        if args.command == "graphs":
            for name, graph in (
                ("react", build_react_graph()), ("plan_execute", build_plan_execute_graph())
            ):
                path = Path("results") / f"{name}.mmd"
                path.parent.mkdir(exist_ok=True)
                path.write_text(graph.get_graph().draw_mermaid(), encoding="utf-8")
                print(path)
            return
        if args.command == "react":
            result = run_react(args.query)
            print_json({
                "answer": result["final_answer"], "completed": result["completed"],
                "stop_reason": result["stop_reason"], "llm_steps": result["step_count"],
                "rag_calls": result["rag_call_count"], "tool_history": result["tool_history"],
                "elapsed_seconds": result["elapsed_seconds"],
                "pending_tool_call": result["pending_tool_call"],
            })
            if result["pending_tool_call"]:
                print("Для HITL запустіть запит через команду start.")
            return
        if args.command in ("start", "run"):
            pause = getattr(args, "pause_after", None)
            start_session(args.query, args.thread_id, args.db,
                          interrupt_after=[pause] if pause else None)
        elif args.command == "resume":
            resume_session(args.thread_id, args.db)
        elif args.command == "update":
            update_session(args.query, args.thread_id, args.db)
        elif args.command in ("approve", "reject"):
            submit_approval(args.thread_id, args.command, args.db)

        snapshot = inspect_session(args.thread_id, args.db)
        print_json(snapshot)
        if snapshot["pending_tool_call"]:
            print("Підтвердіть точні параметри: approve або reject.")
    except ValueError as error:
        parser.exit(1, f"Помилка: {error}\n")


if __name__ == "__main__":
    main()
