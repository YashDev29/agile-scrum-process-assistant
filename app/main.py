"""Terminal interface for the Agile and Scrum Process Assistant."""

import sys
from pathlib import Path

from colorama import Fore, Style, init

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.agent import RAGAgent

init(autoreset=True)


def format_sources(sources):
    grouped = {}
    for source in sources:
        grouped.setdefault(source["source"], set()).add(str(source["page"]))
    return "\n".join(
        f"📄 {source} (pages: {', '.join(sorted(pages, key=lambda p: int(p) if p.isdigit() else p))})"
        for source, pages in grouped.items()
    )


def main():
    print(f"{Fore.CYAN}{'=' * 60}{Style.RESET_ALL}")
    print(f"{Fore.CYAN}AGILE AND SCRUM PROCESS ASSISTANT{Style.RESET_ALL}")
    print(f"{Fore.CYAN}{'=' * 60}{Style.RESET_ALL}")
    try:
        agent = RAGAgent()
        print(f"{Fore.GREEN}Agent ready.{Style.RESET_ALL}")
    except Exception as exc:
        print(f"{Fore.RED}Could not initialize agent: {exc}{Style.RESET_ALL}")
        print(
            f"{Fore.YELLOW}Run document ingestion first: "
            f"python app/ingest.py semantic{Style.RESET_ALL}"
        )
        return

    while True:
        question = input(f"{Fore.GREEN}Your question (exit to quit): {Style.RESET_ALL}").strip()
        if question.lower() in {"exit", "quit", "q"}:
            break
        if not question:
            continue
        try:
            result = agent.query(question)
            print(f"\n{Fore.CYAN}Answer:{Style.RESET_ALL}")
            print(result["answer"])
            if result["sources"]:
                print(f"\n{Fore.CYAN}Sources:{Style.RESET_ALL}")
                print(format_sources(result["sources"]))
            print()
        except Exception as exc:
            print(f"{Fore.RED}Error answering question: {exc}{Style.RESET_ALL}")


if __name__ == "__main__":
    main()
