from hashlib import sha256
from pathlib import Path

import streamlit as st

from document_loader import MAX_FILES, load_passages
from grounded_synthesis import GroundedSynthesizer
from rag_pipeline import Answer, LocalReader, ask, compose_answer, load_embedder
from vector_store import VectorStore


ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="Library PDF Chat", page_icon="📚", layout="centered")


@st.cache_resource(show_spinner=False)
def embedder():
    return load_embedder()


@st.cache_resource(show_spinner=False)
def reader():
    return LocalReader()


@st.cache_resource(show_spinner=False)
def synthesizer():
    return GroundedSynthesizer()


def clear_chat():
    st.session_state["messages"] = []


def clear_documents():
    st.session_state.pop("collection", None)
    st.session_state["upload_key"] = st.session_state.get("upload_key", 0) + 1
    clear_chat()


def show_answer(answer: Answer, turn: int):
    if answer.claims:
        for claim in answer.claims:
            references = " ".join(f"[{index + 1}]" for index in claim.sources)
            st.text(f"{claim.text} {references}")
        for index in sorted({index for claim in answer.claims for index in claim.sources}):
            source = answer.sources[index]
            with st.expander(f"[{index + 1}] {source.passage.document} · page {source.passage.page}",
                             key=f"source-{turn}-{index}"):
                st.text(source.excerpt)
        return
    if answer.text:
        st.text(answer.text)
    if answer.study_task == "application":
        return
    if answer.passage:
        with st.expander(f"Source · {answer.passage.document}, page {answer.passage.page}", key=f"source-{turn}"):
            st.text(answer.excerpt)
    for source in answer.sources:
        with st.container(border=True):
            if source.label:
                st.text(source.label)
            st.text(source.excerpt)
            st.caption(f"Source · {source.passage.document}, page {source.passage.page}")


st.title("Library PDF Chat")
st.write("Ask a question about your PDFs and open the citation to check the source passage.")

with st.sidebar:
    st.header("Documents")
    mode = st.radio("Collection", ["Sample library", "Upload PDFs"])
    if mode == "Sample library":
        files = [(path.name, path.read_bytes()) for path in sorted((ROOT / "documents").glob("*.pdf"))]
    else:
        uploaded = st.file_uploader("PDF files", type=["pdf"], accept_multiple_files=True,
                                    max_upload_size=15, key=f"pdf-{st.session_state.get('upload_key', 0)}",
                                    help="Choose up to five text-based PDFs, 15 MB each.")
        files = [(file.name, file.getvalue()) for file in uploaded]
    for name, _ in files:
        st.text(name)

    signature = tuple(sorted((name, sha256(data).digest()) for name, data in files))
    collection = st.session_state.get("collection")
    if collection and collection[0] != signature:
        st.session_state.pop("collection")
        clear_chat()
        collection = None

    if st.button("Process documents", type="primary", disabled=not files):
        try:
            passages, skipped = load_passages(files)
            with st.spinner("Building the document index. The first run downloads the local models."):
                new_store = VectorStore(passages, embedder())
                reader()
        except ValueError as exc:
            st.error(str(exc))
        except (OSError, ImportError, RuntimeError) as exc:
            if "application control policy" in str(exc).casefold():
                st.error("Windows blocked a library required by the local models. Use a Python environment approved by your Windows administrator, then restart this app.")
            else:
                st.error("The local models could not be loaded. Check the model download or the setup in the README, then retry.")
            print(f"Model initialization failed: {type(exc).__name__}")
        else:
            collection = (signature, new_store, skipped)
            st.session_state["collection"] = collection
            clear_chat()

    if collection:
        _, store, skipped = collection
        indexed = len(files) - len(skipped)
        st.success(f"{indexed} {'PDF' if indexed == 1 else 'PDFs'} indexed · {len(store.passages)} passages")
        if store.backend == "NumPy":
            st.caption("This machine is using NumPy for document search because FAISS could not load.")
        if skipped:
            st.warning("No readable pages in " + ", ".join(skipped))
    clear, reset = st.columns([1, 1.4], gap="small")
    clear.button("Clear chat", on_click=clear_chat, disabled=not collection)
    reset.button("Clear documents", on_click=clear_documents, disabled=not collection and mode != "Upload PDFs")
    st.caption("PDFs and chat stay in this app session. Verify consequential answers against the cited PDF.")

question = st.chat_input("Ask a question about these PDFs", max_chars=400, disabled=not collection)
if not collection:
    st.info("Process the sample library or upload your own PDFs to start.")
    st.stop()

messages = st.session_state.setdefault("messages", [])
if not messages and not question and mode == "Sample library":
    st.caption("Try asking how long students can borrow books or how much black-and-white printing costs.")
elif not messages and not question:
    st.caption("Try “Summarize these notes,” or ask a question that connects two topics.")
for turn, (previous_question, answer) in enumerate(messages):
    with st.chat_message("user", avatar=":material/person:"):
        st.text(previous_question)
    with st.chat_message("assistant", avatar=":material/menu_book:"):
        show_answer(answer, turn)

if question:
    with st.chat_message("user", avatar=":material/person:"):
        st.text(question)
    with st.chat_message("assistant", avatar=":material/menu_book:"):
        try:
            with st.spinner("Checking the documents…"):
                previous = messages[-1][1] if messages else None
                answer = ask(question, store, reader(), previous)
        except (OSError, RuntimeError):
            st.error("The local reader could not complete this question. Try asking again.")
        else:
            if answer.study_task:
                try:
                    with st.spinner("Writing and checking the answer. The first detailed answer downloads the local models."):
                        answer = compose_answer(question, answer, synthesizer())
                except (OSError, ImportError, RuntimeError, ValueError) as exc:
                    st.caption("The writing model could not load. Showing the source excerpts.")
                    print(f"Writing model failed: {type(exc).__name__}")
            show_answer(answer, len(messages))
            messages.append((question, answer))
