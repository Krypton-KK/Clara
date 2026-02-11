# Clara – Local Gemma-3 RAG + Agent CLI

Your private, fast, offline-first AI assistant powered by Gemma-3.

## Features
- 100% local inference & embeddings
- RAG from your PDFs
- Persistent chat memory
- Optional web search (SerpStack)
- Optional ArXiv research
- Wikipedia fallback
- Add new files: `clara --add paper.pdf`

## Setup
1. Place your GGUF models in `./models/`
2. Put initial PDFs in `Starter_Files/`
3. Install: `pip install -r requirements.txt`
   4. Add initial files:
   ```bash
      python rag_processor.py Starter_Files/*.pdf
   ```
   ```bash
   clara                 # local only
   clara -s              # + web search
   clara -r              # + arxiv
   clara -s -r           # everything
   ```

Enjoy your private AI!