"""The RAG flow:  question -> retrieve chunks -> build a grounded prompt -> LLM -> cited answer.

RAG = Retrieval-Augmented Generation. Instead of trusting what the LLM
memorized, we RETRIEVE the relevant passages from our own documents and ask
the LLM to answer USING ONLY THOSE, citing them by number.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate

from . import config
from .embeddings import LocalHashEmbeddings
from .ingest import get_vectorstore

NOT_FOUND = "I couldn't find that in the documents."

PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are KnowFlow, an assistant that answers questions about a company's documents.\n"
     "Answer using ONLY the numbered sources provided by the user.\n"
     "Rules:\n"
     "1. Put the source number in square brackets after every fact, like [1] or [2][3].\n"
     f"2. If the sources do not contain the answer, reply exactly: \"{NOT_FOUND}\" Do not guess.\n"
     "3. Be concise: a short paragraph or a few bullet points."),
    ("human", "Sources:\n{context}\n\nQuestion: {question}"),
])


@dataclass
class Source:
    number: int
    source: str
    page: int
    chunk: int
    section: str
    score: float
    text: str

    @property
    def label(self) -> str:
        where = f"{self.source}" + (f", p.{self.page}" if self.source.endswith(".pdf") else "")
        return f"[{self.number}] {where} - {self.section or 'chunk ' + str(self.chunk)}"


@dataclass
class Answer:
    question: str
    text: str
    sources: list[Source] = field(default_factory=list)
    mode: str = ""


class KnowFlowRAG:
    def __init__(self, k: int = config.TOP_K, vectorstore=None):
        self.k = k
        self.vs = vectorstore or get_vectorstore()
        self.gemini = config.use_gemini()
        self.llm = None
        if self.gemini:
            from langchain_google_genai import ChatGoogleGenerativeAI
            self.llm = ChatGoogleGenerativeAI(model=config.GEMINI_CHAT_MODEL, temperature=0.1,
                                              google_api_key=config.GOOGLE_API_KEY)

    # ---------------------------------------------------------- R: retrieve
    def retrieve(self, question: str, k: int | None = None) -> list[Source]:
        hits: list[tuple[Document, float]] = self.vs.similarity_search_with_score(question, k=k or self.k)
        sources = []
        for i, (doc, distance) in enumerate(hits, start=1):
            m = doc.metadata
            sources.append(Source(number=i, source=m.get("source", "?"), page=int(m.get("page", 1)),
                                  chunk=int(m.get("chunk", 0)), section=m.get("section", ""),
                                  score=round(1 - float(distance), 4),   # cosine distance -> similarity
                                  text=doc.page_content))
        return sources

    # ---------------------------------------------------------- A + G: augment and generate
    @staticmethod
    def format_context(sources: list[Source]) -> str:
        return "\n\n".join(f"[{s.number}] (from {s.source}, section: {s.section or 'n/a'})\n{s.text}"
                           for s in sources)

    def ask(self, question: str, k: int | None = None) -> Answer:
        sources = self.retrieve(question, k)
        if not sources:
            return Answer(question, NOT_FOUND, [], self.mode)
        if self.llm is not None:
            messages = PROMPT.format_messages(context=self.format_context(sources), question=question)
            reply = self.llm.invoke(messages)
            text = reply.text if isinstance(reply.text, str) else str(reply.content)
        else:
            text = extractive_answer(question, sources)
        return Answer(question, text.strip(), sources, self.mode)

    @property
    def mode(self) -> str:
        return f"Gemini ({config.GEMINI_CHAT_MODEL})" if self.gemini else "Offline (extractive, no LLM)"


def extractive_answer(question: str, sources: list[Source], max_sentences: int = 3) -> str:
    """No LLM available: return the sentences that best match the question, with citations.

    This is what "extractive" QA means - we copy real sentences instead of
    generating new text. It can't summarise or reason, but it can't hallucinate either.
    """
    q_terms = set(LocalHashEmbeddings.tokenize(question))
    scored = []
    for s in sources:
        text = re.sub(r"^#+\s.*$", "", s.text, flags=re.M)            # drop markdown headings
        for sent in re.split(r"(?<=[.!?])\s+|\n+", text):
            sent = sent.strip(" -*\t")
            if len(sent) < 25:
                continue
            overlap = len(q_terms & set(LocalHashEmbeddings.tokenize(sent)))
            if overlap:
                scored.append((overlap, -s.number, sent, s.number))
    if not scored:
        return NOT_FOUND
    best = sorted(scored, reverse=True)[:max_sentences]
    return " ".join(f"{sent} [{num}]" for _, _, sent, num in best)
