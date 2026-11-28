"""
Streamlit RAG Chatbot — HR Compensation & Benefits
Embeddings: OpenAI (text-embedding-3-small)
LLM: DeepSeek (deepseek-chat)
Vector Store: FAISS (in-memory over hardcoded 3-page handbook)
"""

import os
from pathlib import Path

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import streamlit as st
from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_deepseek import ChatDeepSeek
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from document_data import HANDBOOK_TITLE, PAGES, get_handbook_documents

# Load local .env if present (safe no-op on Streamlit Cloud)
load_dotenv(Path(__file__).resolve().parent.parent / ".env", override=False)
load_dotenv(Path(__file__).resolve().parent / ".env", override=False)

EMBEDDING_MODEL = "text-embedding-3-small"
LLM_MODEL = "deepseek-chat"

SAMPLE_QUESTIONS = [
    "How much do I need to contribute to get the maximum 401(k) match, and when does it vest?",
    "If I joined on November 10, am I eligible for the April 1 merit review?",
    "Compare the Core PPO and HDHP HSA plans, including the company HSA contribution.",
    "How does the annual performance bonus formula work, and what if I leave on March 10?",
    "Can I split my paid parental leave, and what is the service requirement?",
    "What happens if I resign 6 months after receiving $4,800 in tuition reimbursement?",
    "Does ApexNova offer pet insurance or commuter benefits?",
]

RAG_PROMPT_TEMPLATE = """You are an HR Compensation & Benefits Assistant for ApexNova Technologies.
Answer the employee's question using ONLY the policy excerpts provided below.

RULES:
1. Base every claim strictly on the excerpts below. Do NOT use outside knowledge or invent numbers, dates, or policies.
2. Cite the page number(s) inline, e.g. [Page 1] or [Page 2], for every fact you state.
3. If the excerpts do not contain enough information to answer the question (or only partially answer it), clearly state what is missing and say:
   "I cannot find that in the 2026 Compensation & Benefits Handbook. Please contact HR at comp-benefits@apexnova.example.com."
4. Be concise, structured, and accurate.

POLICY EXCERPTS:
{context}

EMPLOYEE QUESTION:
{question}

ANSWER:"""


def get_secret(key_name: str) -> str:
    """Resolve API key from Streamlit secrets first, then environment variables."""
    try:
        if key_name in st.secrets:
            val = str(st.secrets[key_name]).strip()
            if val:
                return val
    except Exception:
        pass
    return os.getenv(key_name, "").strip()


@st.cache_resource(show_spinner="Indexing 3-page Compensation & Benefits handbook into FAISS...")
def build_vectorstore(openai_api_key: str) -> tuple[FAISS, int]:
    """Chunk the 3-page hardcoded handbook and build the FAISS index."""
    docs = get_handbook_documents()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=650,
        chunk_overlap=100,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(docs)
    embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL, api_key=openai_api_key)
    vectorstore = FAISS.from_documents(chunks, embeddings)
    return vectorstore, len(chunks)


def format_retrieved_context(docs_with_scores) -> str:
    """Format retrieved chunks with page numbers for the LLM prompt."""
    formatted = []
    for doc, _score in docs_with_scores:
        page = doc.metadata.get("page", "?")
        section = doc.metadata.get("section", "")
        formatted.append(f"[Page {page} — {section}]\n{doc.page_content}")
    return "\n\n---\n\n".join(formatted)


def ask_rag(
    question: str,
    vectorstore: FAISS,
    deepseek_api_key: str,
    top_k: int = 4,
) -> tuple[str, list[dict]]:
    """Retrieve top-k chunks from FAISS and generate a grounded answer via deepseek-chat."""
    docs_with_scores = vectorstore.similarity_search_with_score(question, k=top_k)
    context_text = format_retrieved_context(docs_with_scores)

    prompt = PromptTemplate.from_template(RAG_PROMPT_TEMPLATE)
    llm = ChatDeepSeek(
        model=LLM_MODEL,
        temperature=0.0,
        max_tokens=800,
        api_key=deepseek_api_key,
    )
    chain = prompt | llm | StrOutputParser()
    answer = chain.invoke({"context": context_text, "question": question}).strip()

    sources = [
        {
            "page": doc.metadata.get("page", "?"),
            "section": doc.metadata.get("section", ""),
            "score": float(score),
            "content": doc.page_content,
        }
        for doc, score in docs_with_scores
    ]
    return answer, sources


def render_sidebar() -> tuple[str, str, int]:
    """Render configuration, model info, and sample questions in the sidebar."""
    with st.sidebar:
        st.header("⚙️ Configuration")
        st.caption(
            f"**Domain:** HR — Compensation & Benefits\n\n"
            f"**Embeddings:** `{EMBEDDING_MODEL}`\n\n"
            f"**LLM:** `{LLM_MODEL}`\n\n"
            f"**Vector DB:** `FAISS` (3-page handbook)"
        )

        openai_key = get_secret("OPENAI_API_KEY")
        deepseek_key = get_secret("DEEPSEEK_API_KEY")

        if not openai_key:
            openai_key = st.text_input("OpenAI API Key", type="password", help="Used for text-embedding-3-small")
        else:
            st.success("OpenAI API key loaded", icon="✅")

        if not deepseek_key:
            deepseek_key = st.text_input("DeepSeek API Key", type="password", help="Used for deepseek-chat")
        else:
            st.success("DeepSeek API key loaded", icon="✅")

        top_k = st.slider("Retrieved chunks (k)", min_value=2, max_value=6, value=4)

        st.divider()
        st.subheader("💡 Try Asking")
        for idx, q in enumerate(SAMPLE_QUESTIONS):
            if st.button(q, key=f"sample_q_{idx}", use_container_width=True):
                st.session_state["pending_question"] = q

        st.divider()
        if st.button("🗑️ Clear Chat History", use_container_width=True):
            st.session_state["messages"] = []
            st.rerun()

    return openai_key, deepseek_key, top_k


def render_document_viewer():
    """Render the full 3-page handbook so users can verify groundedness."""
    st.subheader(HANDBOOK_TITLE)
    st.caption(
        "Use this viewer to inspect the exact 3-page source text indexed in FAISS "
        "and verify that every chatbot answer is grounded in the document."
    )

    search_term = st.text_input(
        "🔎 Search / filter inside the handbook (case-insensitive)",
        placeholder="e.g., 401(k), HSA, March 15, tuition, cliff...",
    ).strip()

    for page_obj in PAGES:
        page_num = page_obj["page"]
        section = page_obj["section"]
        content = page_obj["content"]

        matches = search_term.lower() in content.lower() if search_term else True
        badge = " ✅ Match" if (search_term and matches) else ""

        with st.expander(f"Page {page_num}: {section}{badge}", expanded=bool(search_term and matches) or page_num == 1):
            if search_term and not matches:
                st.info(f"No matches for `{search_term}` on Page {page_num}.")
            else:
                st.text(content)


def main():
    st.set_page_config(
        page_title="HR Compensation & Benefits RAG Chatbot",
        page_icon="💼",
        layout="wide",
    )

    st.title("💼 HR Compensation & Benefits RAG Chatbot")
    st.caption(
        "Grounded Q&A over the 3-page **ApexNova Technologies 2026 Compensation & Benefits Handbook** "
        "using **OpenAI `text-embedding-3-small`**, **FAISS**, and **DeepSeek `deepseek-chat`**."
    )

    if "messages" not in st.session_state:
        st.session_state["messages"] = []

    openai_key, deepseek_key, top_k = render_sidebar()

    tab_chat, tab_doc = st.tabs(["💬 Ask Compensation & Benefits", "📄 View Source Document (3 Pages)"])

    with tab_doc:
        render_document_viewer()

    with tab_chat:
        if not openai_key or not deepseek_key:
            st.warning(
                "Please provide both `OPENAI_API_KEY` and `DEEPSEEK_API_KEY` in `.env`, "
                "Streamlit Secrets (`st.secrets`), or the sidebar to start chatting."
            )
            st.stop()

        vectorstore, num_chunks = build_vectorstore(openai_key)
        st.info(f"FAISS index ready: **3 pages** split into **{num_chunks} chunks**.", icon="📚")

        # Display chat history
        for msg in st.session_state["messages"]:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if msg["role"] == "assistant" and msg.get("sources"):
                    with st.expander("🔍 Verify Groundedness: Retrieved Context Chunks"):
                        for i, src in enumerate(msg["sources"], start=1):
                            st.markdown(
                                f"**Chunk {i} — Page {src['page']}** (`{src['section']}`) "
                                f"| L2 distance: `{src['score']:.4f}`"
                            )
                            st.code(src["content"], language="text")

        # Accept input either from chat box or sidebar sample button
        user_question = st.chat_input("Ask a question about pay bands, bonus, 401(k), health plans, PTO, parental leave...")
        if not user_question and st.session_state.get("pending_question"):
            user_question = st.session_state.pop("pending_question")

        if user_question:
            st.session_state["messages"].append({"role": "user", "content": user_question})
            with st.chat_message("user"):
                st.markdown(user_question)

            with st.chat_message("assistant"):
                with st.spinner("Searching FAISS & generating grounded answer with deepseek-chat..."):
                    answer, sources = ask_rag(
                        question=user_question,
                        vectorstore=vectorstore,
                        deepseek_api_key=deepseek_key,
                        top_k=top_k,
                    )
                st.markdown(answer)
                with st.expander("🔍 Verify Groundedness: Retrieved Context Chunks"):
                    for i, src in enumerate(sources, start=1):
                        st.markdown(
                            f"**Chunk {i} — Page {src['page']}** (`{src['section']}`) "
                            f"| L2 distance: `{src['score']:.4f}`"
                        )
                        st.code(src["content"], language="text")

            st.session_state["messages"].append(
                {"role": "assistant", "content": answer, "sources": sources}
            )


if __name__ == "__main__":
    main()

