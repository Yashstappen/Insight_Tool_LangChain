import os
from pyexpat.errors import messages
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.documents import Document
import requests
import base64

load_dotenv()
GITHUB_TOKEN = os.getenv("GITHUB_TOKEN")
GROQ_TOKEN = os.getenv("GROQ_TOKEN")

def parse_url(url):
    parts = url.split("/")
    return parts[-2] + "/" + parts[-1]

def fetch_repo(url):
    repo_path = parse_url(url)
    headers = {"Authorization": f"token {GITHUB_TOKEN}"}

    response = requests.get(f"https://api.github.com/repos/{repo_path}", headers=headers)

    repo_data = response.json()
    languages = fetch_languages(repo_path, headers)
    readme = fetch_readme(repo_path, headers)
    file_tree = fetch_file_tree(repo_path, headers)

    return{
        "name" : repo_data["name"],
        "description" : repo_data["description"],
        "languages" : languages,
        "readme" : readme,
        "file_tree" : file_tree
    }

def fetch_languages(repo_path, headers):
    response = requests.get(f"https://api.github.com/repos/{repo_path}/languages", headers=headers) 
    return response.json()

def fetch_readme(repo_path, headers):
    response = requests.get(f"https://api.github.com/repos/{repo_path}/readme", headers=headers)
    readme_content = base64.b64decode(response.json()["content"]).decode("utf-8")
    return readme_content

def fetch_file_tree(repo_path, headers):
    response = requests.get(f"https://api.github.com/repos/{repo_path}/git/trees/HEAD?recursive=1", headers=headers)
    return [item["path"] for item in response.json()["tree"]]

def load_repo(repo_data):
    docs = []
    docs.append(Document(page_content = repo_data["description"]))
    docs.append(Document(page_content = (", ").join(repo_data["languages"].keys())))
    docs.append(Document(page_content = ("\n").join(repo_data["file_tree"])))
    docs.append(Document(page_content = repo_data["readme"]))
    return docs

def split_docs(docs):
    splitter = RecursiveCharacterTextSplitter(chunk_size = 500, chunk_overlap = 50)
    return splitter.split_documents(docs)

def create_vectorstore(docs):
    embeddings = HuggingFaceEmbeddings(model_name = "all-MiniLM-L6-v2")
    vectorstore = FAISS.from_documents(docs, embeddings)
    return vectorstore

def retriever(vectorstore, query):
    retriever = vectorstore.as_retriever(search_kwargs = {"k" : 3})
    return retriever.invoke(query)

def insight(retrieved_docs):
    llm = ChatGroq(api_key=GROQ_TOKEN, model="llama-3.3-70b-versatile")
    
    context = "\n\n".join([doc.page_content for doc in retrieved_docs])
    
    system_prompt = """You are analyzing a GitHub repository for a user.
    Return your response in exactly this format:

    Summary: ...
    Languages: ...
    Difficulty: easy / intermediate / hard — [one line reason]
    Worth it: yes / no — [one line reason]

    Be concise and based only on the provided context."""

    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=f"Here are the relevant chunks:\n\n{context}")
    ]
    
    response = llm.invoke(messages)
    return response.content

def main():
    url = input("Enter GitHub repo URL: ")
    
    repo_data = fetch_repo(url)
    docs = load_repo(repo_data)
    split = split_docs(docs)
    vectorstore = create_vectorstore(split)
    retrieved = retriever(vectorstore, "what does this repo do, languages, complexity")
    result = insight(retrieved)
    print(result)

if __name__ == "__main__":
    main()