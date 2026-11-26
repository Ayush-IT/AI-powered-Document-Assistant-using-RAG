"""RAG pipeline: PDF loading -> cleaning -> chunking -> embeddings -> FAISS -> grounded answers.
Providers: Gemini (default), OpenAI, Azure OpenAI."""
import os
import re
import tempfile
from dataclasses import dataclass

from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_openai import (AzureChatOpenAI, AzureOpenAIEmbeddings,
                              ChatOpenAI, OpenAIEmbeddings)
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

PROVIDER = os.getenv("LLM_PROVIDER", "gemini").lower()  # gemini | openai | azure
# Separate index per provider: embeddings from different models are not compatible.
INDEX_DIR = f"faiss_index_{PROVIDER}"
CHUNK_SIZE, CHUNK_OVERLAP = 1000, 150
TOP_K = 5
# FAISS returns L2 distance (lower = more similar) on normalised embeddings.
# Distance 1.0 ~ cosine similarity 0.5. Tune via MAX_DISTANCE in .env.
MAX_DISTANCE = float(os.getenv("MAX_DISTANCE", "1.0" if PROVIDER == "gemini" else "1.1"))

NOT_FOUND_MSG = ("I couldn't find this information in the uploaded documents. "
                 "Try rephrasing the question, or upload the relevant document.")

ANSWER_PROMPT = ChatPromptTemplate.from_template(
    """You are a company document assistant. Answer the question using ONLY the context below.
Rules:
- If the context does not contain the answer, reply exactly: "NOT_FOUND".
- Never use outside knowledge or guess. Quote numbers, dates and conditions precisely.
- Mention the document name and page when stating a fact, e.g. (Leave_Policy.pdf, p.3).

Context:
{context}

Question: {question}

Answer:"""
)

CONDENSE_PROMPT = ChatPromptTemplate.from_template(
    """Rewrite the follow-up question as a standalone question using the chat history.
Return only the rewritten question.

Chat history:
{history}

Follow-up question: {question}

Standalone question:"""
)


@dataclass
class Source:
    file: str
    page: int
    snippet: str


def get_embeddings():
    if PROVIDER == "gemini":
        return GoogleGenerativeAIEmbeddings(
            model=os.getenv("GEMINI_EMBEDDING_MODEL", "models/gemini-embedding-001"))
    if PROVIDER == "azure":
        return AzureOpenAIEmbeddings(
            azure_deployment=os.environ["AZURE_OPENAI_EMBEDDING_DEPLOYMENT"],
            api_version=os.getenv("AZURE_OPENAI_API_VERSION", "2024-06-01"))
    return OpenAIEmbeddings(model=os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"))


def get_llm():
    if PROVIDER == "gemini":
        return ChatGoogleGenerativeAI(
            model=os.getenv("GEMINI_CHAT_MODEL", "gemini-3.8-flash"), temperature=0)
    if PROVIDER == "azure":
        return AzureChatOpenAI(
            azure_deployment=os.environ["AZURE_OPENAI_CHAT_DEPLOYMENT"],
            api_version=os.getenv("AZURE_OPENAI_API_VERSION", "2024-06-01"),
            temperature=0)
    return ChatOpenAI(model=os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini"), temperature=0)


def clean_text(text: str) -> str:
    text = re.sub(r"-\n(\w)", r"\1", text)      # re-join hyphenated line breaks
    text = re.sub(r"[ \t]+", " ", text)          # collapse spaces
    text = re.sub(r"\n{3,}", "\n\n", text)       # collapse blank lines
    return text.strip()


def load_pdf(name: str, data: bytes):
    """Extract per-page text from PDF bytes; page numbers are 1-indexed."""
    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
        tmp.write(data)
        path = tmp.name
    try:
        pages = PyPDFLoader(path).load()
    finally:
        os.remove(path)
    docs = []
    for p in pages:
        p.page_content = clean_text(p.page_content)
        if not p.page_content:  # blank or scanned page (would need OCR)
            continue
        p.metadata = {"source": name, "page": p.metadata.get("page", 0) + 1}
        docs.append(p)
    return docs


class DocumentAssistant:
    def __init__(self):
        self.embeddings = get_embeddings()
        self.llm = get_llm()
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
        self.store = None
        if os.path.isdir(INDEX_DIR):
            self.store = FAISS.load_local(INDEX_DIR, self.embeddings,
                                          allow_dangerous_deserialization=True)  # our own index

    # ---------- indexing ----------
    def add_pdfs(self, files):
        """files: list of (filename, bytes). Returns {filename: chunk_count}."""
        report = {}
        for name, data in files:
            if name in self.indexed_files():
                report[name] = 0  # already indexed
                continue
            chunks = self.splitter.split_documents(load_pdf(name, data))
            if not chunks:
                report[name] = -1  # no extractable text
                continue
            if self.store is None:
                self.store = FAISS.from_documents(chunks, self.embeddings)
            else:
                self.store.add_documents(chunks)
            report[name] = len(chunks)
        if self.store is not None:
            self.store.save_local(INDEX_DIR)
        return report

    def indexed_files(self):
        if self.store is None:
            return []
        return sorted({d.metadata["source"] for d in self.store.docstore._dict.values()})

    def clear(self):
        self.store = None
        if os.path.isdir(INDEX_DIR):
            for f in os.listdir(INDEX_DIR):
                os.remove(os.path.join(INDEX_DIR, f))
            os.rmdir(INDEX_DIR)

    # ---------- querying ----------
    def _standalone(self, question, history):
        if not history:
            return question
        text = "\n".join(f"{r}: {c}" for r, c in history[-6:])
        return (CONDENSE_PROMPT | self.llm | StrOutputParser()).invoke(
            {"history": text, "question": question}).strip()

    def ask(self, question, history=None):
        """Returns (answer, [Source]). Sources are empty when the answer isn't in the documents."""
        if self.store is None:
            return "Please upload and process at least one PDF first.", []

        query = self._standalone(question, history or [])
        hits = [(d, s) for d, s in self.store.similarity_search_with_score(query, k=TOP_K)
                if s <= MAX_DISTANCE]
        if not hits:
            return NOT_FOUND_MSG, []

        context = "\n\n".join(
            f"[{d.metadata['source']}, p.{d.metadata['page']}]\n{d.page_content}" for d, _ in hits)
        answer = (ANSWER_PROMPT | self.llm | StrOutputParser()).invoke(
            {"context": context, "question": query}).strip()
        if "NOT_FOUND" in answer:
            return NOT_FOUND_MSG, []

        seen, sources = set(), []
        for d, _ in hits:
            key = (d.metadata["source"], d.metadata["page"])
            if key not in seen:
                seen.add(key)
                sources.append(Source(key[0], key[1], d.page_content[:300] + "..."))
        return answer, sources
