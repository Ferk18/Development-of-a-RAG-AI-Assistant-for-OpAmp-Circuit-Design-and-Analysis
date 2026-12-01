# In terminal: python -m streamlit run app_v2.py 

import requests
import streamlit as st

from rag.rag_pipeline import generate_rag_response


# ==========================================
# CONFIGURATION
# ==========================================

OLLAMA_BASE_URL = "http://localhost:11434"

DEFAULT_MODEL = "llama3.2:3b"


# ==========================================
# STREAMLIT PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Circuit Doctor | Local AI Assistant",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ==========================================
# OLLAMA CONNECTION
# ==========================================

def get_ollama_models():
    """
    Return locally installed Ollama models.
    """

    try:

        response = requests.get(
            f"{OLLAMA_BASE_URL}/api/tags",
            timeout=3
        )

        response.raise_for_status()

        return [
            model.get("name", "")
            for model in response.json().get("models", [])
            if model.get("name")
        ]

    except requests.RequestException:

        return []


# ==========================================
# SESSION STATE
# ==========================================

if "messages" not in st.session_state:

    st.session_state.messages = []


if "pending_prompt" not in st.session_state:

    st.session_state.pending_prompt = None


# ==========================================
# HEADER
# ==========================================

st.title("🩺 Circuit Doctor")

st.subheader(
    "A RAG-Based Assistant for Design and Troubleshooting "
    "of Electronic Circuits"
)

st.caption(
    "Generative AI + Retrieval-Augmented Generation | "
    "Streamlit + Ollama + ChromaDB"
)


# ==========================================
# SIDEBAR
# ==========================================

models = get_ollama_models()

ollama_ready = bool(models)

with st.sidebar:

    st.header("⚙️ System Configuration")

    st.markdown("### Local AI Status")

    if ollama_ready:

        st.success("Ollama is reachable")

        st.caption(
            f"{len(models)} locally available model(s)"
        )

        selected_model = st.selectbox(
            "Choose an installed model",
            options=models,
            index=(
                models.index(DEFAULT_MODEL)
                if DEFAULT_MODEL in models
                else 0
            )
        )

    else:

        st.error("Ollama is not reachable")

        selected_model = st.text_input(
            "Model name",
            value=DEFAULT_MODEL
        )

        st.caption(
            "Start Ollama and make sure a model is installed."
        )

    st.divider()

    st.markdown("### Knowledge Base")

    try:

        from rag.retriever import collection

        document_count = collection.count()

        st.success("ChromaDB connected")

        st.metric(
            "Indexed document chunks",
            document_count
        )

    except Exception as error:

        st.error("Knowledge base unavailable")

        st.caption(str(error))

    st.divider()

    if st.button(
        "🗑️ Clear conversation",
        use_container_width=True
    ):

        st.session_state.messages = []

        st.session_state.pending_prompt = None

        st.rerun()


# ==========================================
# MAIN PAGE LAYOUT
# ==========================================

intro, project = st.columns(
    [1.5, 1],
    gap="large"
)


with intro:

    st.markdown("### Welcome to Circuit Doctor!")

    st.write(
        """
        Circuit Doctor is an educational AI assistant designed
        to help students understand and troubleshoot electronic
        circuits, particularly operational amplifier configurations.

        The application combines a local Large Language Model
        with a technical knowledge base using Retrieval-Augmented
        Generation (RAG).
        """
    )


with project:

    st.markdown("### 💡 Try asking")

    examples = [

        "What is an operational amplifier?",

        "Explain an inverting amplifier.",

        "What are the voltage limitations of an LM358?",

        "Why does an op-amp output become saturated?"

    ]

    for index, example in enumerate(examples):

        if st.button(
            example,
            key=f"example_{index}",
            use_container_width=True
        ):

            st.session_state.pending_prompt = example


# ==========================================
# CONNECTION WARNINGS
# ==========================================

if not ollama_ready:

    st.warning(
        "Ollama is not responding at "
        "http://localhost:11434. "
        "AI responses require Ollama to be running."
    )


# ==========================================
# CONVERSATION DISPLAY
# ==========================================

st.divider()

st.markdown("### 💬 Conversation")


for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        # Display retrieved references from saved messages

        if (
            message["role"] == "assistant"
            and message.get("sources")
        ):

            with st.expander(
                f"📚 Technical references "
                f"({len(message['sources'])})"
            ):

                for index, source in enumerate(
                    message["sources"],
                    start=1
                ):

                    st.markdown(
                        f"**{index}. {source['source']}**"
                    )

                    st.caption(
                        f"Page: {source['page']} | "
                        f"Cosine distance: "
                        f"{source['distance']:.4f}"
                    )


# ==========================================
# USER INPUT
# ==========================================

pending = st.session_state.pending_prompt

user_prompt = st.chat_input(
    "Describe your circuit or ask an electronics question..."
)

if pending and not user_prompt:

    user_prompt = pending

    st.session_state.pending_prompt = None


# ==========================================
# GENERATE RESPONSE
# ==========================================

if user_prompt:

    # Store user message

    st.session_state.messages.append({
        "role": "user",
        "content": user_prompt
    })

    with st.chat_message("user"):

        st.markdown(user_prompt)

    with st.chat_message("assistant"):

        if not ollama_ready:

            answer = (
                "I cannot generate a response because "
                "Ollama is not reachable. Start Ollama "
                "and try again."
            )

            sources = []

            st.error(answer)

        else:

            try:

                with st.spinner(
                    f"Circuit Doctor is analyzing your question "
                    f"using {selected_model} and the knowledge base..."
                ):

                    # Exclude the current user message
                    # from previous conversation history

                    history = st.session_state.messages[:-1]

                    answer, sources = generate_rag_response(
                        question=user_prompt,
                        history=history,
                        model=selected_model
                    )

                if not answer:

                    answer = (
                        "The model returned an empty response. "
                        "Please try again."
                    )

                st.markdown(answer)

                # Display retrieved technical references

                if sources:

                    with st.expander(
                        f"📚 Technical references ({len(sources)})"
                    ):

                        for index, source in enumerate(
                            sources,
                            start=1
                        ):

                            st.markdown(
                                f"**{index}. {source['source']}**"
                            )

                            st.caption(
                                f"Page: {source['page']} | "
                                f"Cosine distance: "
                                f"{source['distance']:.4f}"
                            )

                else:

                    st.warning(
                        "No technical documents were retrieved. "
                        "The response may not be supported "
                        "by the local knowledge base."
                    )

            except requests.Timeout:

                answer = (
                    "The connection to Ollama timed out. "
                    "Try again or use a smaller model."
                )

                sources = []

                st.error(answer)

            except Exception as error:

                answer = (
                    "An error occurred while generating "
                    "the response.\n\n"
                    f"Technical detail: `{error}`"
                )

                sources = []

                st.error(answer)

    # Save assistant response and references

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer,
        "sources": sources
    })


# ==========================================
# FOOTER
# ==========================================

st.divider()

st.caption(
    "Circuit Doctor | University Generative AI Project | "
    "Powered by Ollama, Llama 3.2 and ChromaDB"
)
