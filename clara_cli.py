# clara_cli.py
import os
import sys
from rich.console import Console
from rich.markdown import Markdown
from agent import create_agent, chat_db, files_db
from rag_processor import add_pdfs
from embeddings import get_local_embeddings

console = Console()

def save_to_chat_db(user_msg: str, assistant_msg: str):
    from langchain_core.documents import Document
    doc = Document(page_content=f"Q: {user_msg}\nA: {assistant_msg}", metadata={"type": "chat"})
    chat_db.add_documents([doc])

def main():
    enable_search = "--search" in sys.argv or "-s" in sys.argv
    enable_research = "--research" in sys.argv or "-r" in sys.argv

    if "--add" in sys.argv:
        idx = sys.argv.index("--add")
        files = sys.argv[idx+1:]
        if not files:
            console.print("[red]No files specified.[/red]")
            return
        add_pdfs(files)
        return

    agent, memory = create_agent(enable_search, enable_research)

    console.print(Markdown("# Clara – Your Local Gemma-3 Assistant"))
    console.print(f"RAG: [green]ON[/green] | Web Search: [{'green' if enable_search else 'red'}]{'ON' if enable_search else 'OFF'}[/] | ArXiv: [{'green' if enable_research else 'red'}]{'ON' if enable_research else 'OFF'}[/]")
    console.print("Type 'bye' or 'exit' to quit.\n")

    while True:
        try:
            user_input = console.input("[bold cyan]You:[/bold cyan] ")
            if user_input.lower() in ["bye", "exit", "quit"]:
                console.print("[yellow]Goodbye![/yellow]")
                break

            response = agent.invoke({"input": user_input})
            answer = response["output"]

            console.print(Markdown(f"**Clara:** {answer}"))
            save_to_chat_db(user_input, answer)

        except KeyboardInterrupt:
            console.print("\n[yellow]Goodbye![/yellow]")
            break
        except Exception as e:
            console.print(f"[red]Error: {e}[/red]")

if __name__ == "__main__":
    main()