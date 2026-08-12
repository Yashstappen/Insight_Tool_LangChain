# GitHub Repo Insight Tool — LangChain Version

A rebuild of the GitHub Repo Insight Tool using LangChain, demonstrating how the same RAG pipeline can be implemented with a production-grade framework.

Paste a GitHub URL. Get a structured insight report in seconds.

---

## How It Works

```
GitHub URL → fetch → split → embed → retrieve → generate → report
```

Built using LangChain's component abstractions:

| Step | LangChain Component |
|------|-------------------|
| Fetch repo data | GitHub API via `requests` |
| Split content | `RecursiveCharacterTextSplitter` |
| Embed chunks | `HuggingFaceEmbeddings` (all-MiniLM-L6-v2) |
| Store & retrieve | `FAISS` vector store |
| Generate insight | `ChatGroq` (Llama 3.3 70B) |

---

## Stack

- `LangChain` — RAG pipeline framework
- `FAISS` — vector storage and similarity search
- `HuggingFace sentence-transformers` — local embeddings
- `Groq API` (Llama 3.3 70B) — free, fast LLM inference
- `GitHub API` — repo metadata, README, languages, file tree

---

## Setup

**1. Clone the repo**
```bash
git clone https://github.com/Yashstappen/Insight-Tool-LangChain
cd Insight-Tool-LangChain
```

**2. Create and activate virtual environment**
```bash
python -m venv .venv
.venv\Scripts\activate
```

**3. Install dependencies**
```bash
pip install -r requirements.txt
```

**4. Add API keys**

Create a `.env` file:
```
GITHUB_TOKEN=your_github_token
GROQ_TOKEN=your_groq_api_key
```

**5. Run**
```bash
python main.py
```

---

## Example Output

**Input:** `https://github.com/gkamradt/langchain-tutorials`

```
Summary: The repository contains tutorials and projects related to the
LangChain Library, including Auto-Evaluator and Summarization tools.

Languages: Python

Difficulty: intermediate — The projects have a range of difficulties,
from novice to advanced, but overall require some expertise.

Worth it: yes — Provides a variety of open-sourced projects and tutorials,
making it a valuable resource for learning LangChain.
```

---

## Relation to Original

This is a LangChain rebuild of [Github-Insight-Tool](https://github.com/Yashstappen/Github-Insight-Tool), which implements the same pipeline from scratch using only `sentence-transformers`, `numpy`, and the `groq` SDK — no frameworks.

---

## Author

Yash — BTech AIML, SMVIT Bangalore  
[GitHub](https://github.com/Yashstappen) · [LinkedIn](https://www.linkedin.com/in/yash-sharma-34361a340/)