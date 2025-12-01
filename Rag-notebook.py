import warnings

warnings.filterwarnings("ignore", category=FutureWarning)

import os
import glob
from pathlib import Path

import streamlit as st

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    DirectoryLoader,
    CSVLoader,
    Docx2txtLoader,
)
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain.prompts import PromptTemplate, ChatPromptTemplate
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory, ConversationSummaryBufferMemory


###############################################################################
#                         Paths and basic config
###############################################################################

BASE_DIR = Path(__file__).resolve().parent
TMP_DIR = BASE_DIR.joinpath("data", "tmp")
LOCAL_VECTOR_STORE_DIR = BASE_DIR.joinpath("data", "vector_stores")

TMP_DIR.mkdir(parents=True, exist_ok=True)
LOCAL_VECTOR_STORE_DIR.mkdir(parents=True, exist_ok=True)


###############################################################################
#                         Core RAG building blocks
###############################################################################


def delete_temp_files() -> None:
    """Delete any previously uploaded temp files."""
    for f in glob.glob(TMP_DIR.as_posix() + "/*"):
        try:
            os.remove(f)
        except OSError:
            pass


def langchain_document_loader() -> list:
    """
    Load files from TMP_DIR as LangChain Documents.
    Supports txt, pdf, csv and docx – same idea as in the notebook.
    """
    documents = []

    txt_loader = DirectoryLoader(
        TMP_DIR.as_posix(), glob="**/*.txt", loader_cls=TextLoader, show_progress=True
    )
    documents.extend(txt_loader.load())

    pdf_loader = DirectoryLoader(
        TMP_DIR.as_posix(), glob="**/*.pdf", loader_cls=PyPDFLoader, show_progress=True
    )
    documents.extend(pdf_loader.load())

    csv_loader = DirectoryLoader(
        TMP_DIR.as_posix(),
        glob="**/*.csv",
        loader_cls=CSVLoader,
        show_progress=True,
        loader_kwargs={"encoding": "utf8"},
    )
    documents.extend(csv_loader.load())

    doc_loader = DirectoryLoader(
        TMP_DIR.as_posix(),
        glob="**/*.docx",
        loader_cls=Docx2txtLoader,
        show_progress=True,
    )
    documents.extend(doc_loader.load())

    return documents


def split_documents_to_chunks(documents: list):
    """Split documents into chunks using RecursiveCharacterTextSplitter."""
    text_splitter = RecursiveCharacterTextSplitter(
        separators=["\n\n", "\n", " ", ""],
        chunk_size=3000,  # Increased for larger documents
        chunk_overlap=300,  # Increased overlap for better context
    )
    return text_splitter.split_documents(documents)


def create_embeddings(openai_api_key: str) -> OpenAIEmbeddings:
    """Create OpenAI embeddings (text-embedding-ada-002)."""
    return OpenAIEmbeddings(
        model="text-embedding-ada-002",
        api_key=openai_api_key,
    )


def create_vectorstore(chunks: list, embeddings: OpenAIEmbeddings, name: str) -> Chroma:
    """Create and persist a Chroma vector store."""
    persist_directory = LOCAL_VECTOR_STORE_DIR.joinpath(name)
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=persist_directory.as_posix(),
    )
    return vector_store


def load_vectorstore(name: str, embeddings: OpenAIEmbeddings) -> Chroma:
    """Load an existing Chroma vector store by name."""
    persist_directory = LOCAL_VECTOR_STORE_DIR.joinpath(name)
    return Chroma(
        embedding_function=embeddings,
        persist_directory=persist_directory.as_posix(),
    )


def create_retriever(vector_store: Chroma, k: int = 8):
    """Simple similarity-based retriever.
    Using k=8 to retrieve more relevant documents for better answers."""
    return vector_store.as_retriever(search_type="similarity", search_kwargs={"k": k})


def create_memory(
    model_name: str = "gpt-3.5-turbo",
    openai_api_key: str | None = None,
    memory_max_token: int | None = None,
):
    """
    Create memory for the conversational chain.
    - For gpt-3.5-turbo use a ConversationSummaryBufferMemory (handles token limits better).
    - For other models, use a simple ConversationBufferMemory.
    """
    if model_name == "gpt-3.5-turbo":
        if memory_max_token is None:
            memory_max_token = 2000  # Increased for larger context
        memory = ConversationSummaryBufferMemory(
            max_token_limit=memory_max_token,
            llm=ChatOpenAI(
                model_name="gpt-3.5-turbo",
                api_key=openai_api_key,
                temperature=0.1,
            ),
            return_messages=True,
            memory_key="chat_history",
            output_key="answer",
            input_key="question",
        )
    else:
        memory = ConversationBufferMemory(
            return_messages=True,
            memory_key="chat_history",
            output_key="answer",
            input_key="question",
        )
    return memory


def answer_template(language: str = "english") -> str:
    """
    Template from the notebook:
    answer based only on retrieved context + chat history, in a target language.
    """
    template = f"""Answer the question at the end, using only the following context (delimited by <context></context>).
Your answer must be in the language at the end. 

<context>
{{chat_history}}

{{context}} 
</context>

Question: {{question}}

Language: {language}.
"""
    return template


def create_conversational_chain(
    retriever,
    openai_api_key: str,
    language: str = "english",
    model_name: str = "gpt-3.5-turbo",
):
    """
    Create a ConversationalRetrievalChain using OpenAI models:
    - One LLM rephrases the follow-up question to a standalone question.
    - Another LLM answers using retrieved documents + chat history.
    
    Uses OpenAI API (supports large documents with 16K context window for gpt-3.5-turbo-0125).
    """
    # Prompt to get a standalone question
    condense_question_prompt = PromptTemplate(
        input_variables=["chat_history", "question"],
        template="""Given the following conversation and a follow up question, 
rephrase the follow up question to be a standalone question, in its original language.\n\n
Chat History:\n{chat_history}\n
Follow Up Input: {question}\n
Standalone question:""",
    )

    # Prompt to answer using context
    answer_prompt = ChatPromptTemplate.from_template(
        answer_template(language=language)
    )

    # Memory
    memory = create_memory(
        model_name=model_name,
        openai_api_key=openai_api_key,
    )

    # LLMs (OpenAI)
    standalone_query_llm = ChatOpenAI(
        api_key=openai_api_key,
        model=model_name,
        temperature=0.1,
    )
    answer_llm = ChatOpenAI(
        api_key=openai_api_key,
        model=model_name,
        temperature=0.5,
        model_kwargs={"top_p": 0.95},
    )

    chain = ConversationalRetrievalChain.from_llm(
        condense_question_prompt=condense_question_prompt,
        combine_docs_chain_kwargs={"prompt": answer_prompt},
        condense_question_llm=standalone_query_llm,
        llm=answer_llm,
        memory=memory,
        retriever=retriever,
        chain_type="stuff",
        verbose=False,
        return_source_documents=True,
    )

    return chain, memory


###############################################################################
#                         Streamlit UI (simple)
###############################################################################


def init_session_state():
    if "chain" not in st.session_state:
        st.session_state.chain = None
    if "memory" not in st.session_state:
        st.session_state.memory = None
    if "vector_store_name" not in st.session_state:
        st.session_state.vector_store_name = ""
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "assistant_language" not in st.session_state:
        st.session_state.assistant_language = "english"


def clear_chat_history():
    st.session_state.messages = [
        {"role": "assistant", "content": "How can I assist you today?"}
    ]
    if st.session_state.memory is not None:
        try:
            st.session_state.memory.clear()
        except Exception:
            pass


def build_vectorstore_from_uploads(uploaded_files, openai_api_key: str):
    """
    - Save uploaded docs to TMP_DIR
    - Load & split
    - Build Chroma vector store
    - Create retriever and RAG chain
    """
    if not uploaded_files:
        st.warning("Please upload at least one document.")
        return

    if not st.session_state.vector_store_name:
        st.warning("Please provide a vectorstore name.")
        return

    if not openai_api_key:
        st.warning("Please provide an OpenAI API key.")
        return

    # 1. Clean temp dir and save files
    delete_temp_files()
    for uploaded_file in uploaded_files:
        temp_path = TMP_DIR.joinpath(uploaded_file.name)
        with open(temp_path, "wb") as f:
            f.write(uploaded_file.read())

    # 2. Load, split, embed, build vector store
    documents = langchain_document_loader()
    if not documents:
        st.warning("No text content could be loaded from the uploaded files.")
        return

    chunks = split_documents_to_chunks(documents)
    embeddings = create_embeddings(openai_api_key=openai_api_key)
    vector_store = create_vectorstore(
        chunks=chunks,
        embeddings=embeddings,
        name=st.session_state.vector_store_name,
    )

    retriever = create_retriever(vector_store)
    chain, memory = create_conversational_chain(
        retriever=retriever,
        openai_api_key=openai_api_key,
        language=st.session_state.assistant_language,
        model_name="gpt-3.5-turbo",
    )

    st.session_state.chain = chain
    st.session_state.memory = memory

    clear_chat_history()
    st.success(
        f"Vectorstore '{st.session_state.vector_store_name}' created and RAG chatbot is ready."
    )


def load_existing_vectorstore(name: str, openai_api_key: str):
    """Load an already created vectorstore and rebuild the RAG chain."""
    if not name:
        st.warning("Please select a saved vectorstore.")
        return

    if not openai_api_key:
        st.warning("Please provide an OpenAI API key.")
        return

    embeddings = create_embeddings(openai_api_key=openai_api_key)
    vector_store = load_vectorstore(name=name, embeddings=embeddings)
    retriever = create_retriever(vector_store)
    chain, memory = create_conversational_chain(
        retriever=retriever,
        openai_api_key=openai_api_key,
        language=st.session_state.assistant_language,
        model_name="gpt-3.5-turbo",
    )
    st.session_state.vector_store_name = name
    st.session_state.chain = chain
    st.session_state.memory = memory
    clear_chat_history()
    st.success(f"Vectorstore '{name}' loaded and RAG chatbot is ready.")


def get_response_from_chain(prompt: str):
    """Invoke the chain, append to chat history, and display answer + sources."""
    if st.session_state.chain is None:
        st.info("Please create or load a vectorstore first.")
        return

    response = st.session_state.chain.invoke({"question": prompt})
    answer = response["answer"]

    st.session_state.messages.append({"role": "user", "content": prompt})
    st.session_state.messages.append({"role": "assistant", "content": answer})

    st.chat_message("user").write(prompt)
    with st.chat_message("assistant"):
        st.markdown(answer)
        with st.expander("Source documents"):
            docs_text = ""
            for doc in response["source_documents"]:
                source = str(doc.metadata.get("source", ""))
                page = doc.metadata.get("page")
                if page is not None:
                    source += f" (page {page})"
                docs_text += f"**Source**: {source}\n\n{doc.page_content}\n\n\n"
            st.markdown(docs_text)


def main():
    st.set_page_config(page_title="Simple RAG Chatbot", page_icon="🤖")
    st.title("Unibot 360 RAG Chatbot")

    init_session_state()

    # Sidebar: API key, language, vectorstore controls
    with st.sidebar:
        st.markdown("**OpenAI API Key**")
        default_key = os.environ.get("OPENAI_API_KEY", "")
        openai_api_key = st.text_input(
            "OPENAI_API_KEY",
            value=default_key,
            type="password",
            placeholder="Insert your OpenAI API key",
        )
        if not openai_api_key:
            st.info("Set OPENAI_API_KEY in your env or paste it here.")
        st.session_state["openai_api_key"] = openai_api_key

        st.session_state.assistant_language = st.selectbox(
            "Answer language",
            options=[
                "english",
                "french",
                "spanish",
                "german",
                "arabic",
                "chinese",
                "portuguese",
                "italian",
            ],
            index=0,
        )

        st.text_input(
            "Vectorstore name",
            key="vector_store_name",
            placeholder="e.g. my_docs_db",
        )

        st.write("---")
        uploaded_files = st.file_uploader(
            "Upload documents to index (pdf, txt, docx, csv)",
            type=["pdf", "txt", "docx", "csv"],
            accept_multiple_files=True,
        )

        if st.button("Create / Update vectorstore from uploaded documents"):
            if not openai_api_key:
                st.warning("Please provide an OpenAI API key first.")
            else:
                with st.spinner("Building vectorstore..."):
                    build_vectorstore_from_uploads(
                        uploaded_files=uploaded_files,
                        openai_api_key=openai_api_key,
                    )

        st.write("---")
        # List any existing vectorstores to load
        existing_dbs = [
            p.name for p in LOCAL_VECTOR_STORE_DIR.iterdir() if p.is_dir()
        ]
        if existing_dbs:
            selected_db = st.selectbox(
                "Load existing vectorstore", options=[""] + existing_dbs
            )
            if st.button("Load selected vectorstore"):
                if not openai_api_key:
                    st.warning("Please provide an OpenAI API key first.")
                else:
                    with st.spinner("Loading vectorstore..."):
                        load_existing_vectorstore(
                            name=selected_db,
                            openai_api_key=openai_api_key,
                        )
        else:
            st.caption("No existing vectorstores found yet.")

    st.divider()
    col1, col2 = st.columns([7, 3])
    with col1:
        st.subheader("Chat with your documents")
    with col2:
        st.button("Clear Chat History", on_click=clear_chat_history)

    if not st.session_state.messages:
        clear_chat_history()

    for msg in st.session_state.messages:
        st.chat_message(msg["role"]).write(msg["content"])

    if prompt := st.chat_input("Ask a question about your documents"):
        # Get API key from session state or env
        openai_api_key = st.session_state.get("openai_api_key") or os.environ.get("OPENAI_API_KEY", "")
        if not openai_api_key:
            st.info("Please provide your OpenAI API key to continue.")
            st.stop()
        with st.spinner("Thinking..."):
            get_response_from_chain(prompt)


if __name__ == "__main__":
    main()
