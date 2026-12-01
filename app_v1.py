# In terminal: python -m streamlit run app.py 

import requests
import streamlit as st
from rag.rag_pipeline import generate_rag_response

OLLAMA_BASE_URL = "http://localhost:11434"
DEFAULT_MODEL = "llama3.2:3b"

st.set_page_config(
    page_title="Circuit Doctor | Local AI Chatbot",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

SYSTEM_PROMPT = """You are Circuit Doctor, an educational AI assistant for electronics and
operational amplifier (op-amp) design and troubleshooting.

This is an early-stage university project prototype. Be friendly, clear, and concise.
Help explain basic electronics and op-amp concepts. If a question requires detailed
circuit calculations, exact component specifications, or a datasheet that was not supplied,
state the limitation and ask for missing information. Do not invent datasheet specifications
or claim a fault is confirmed without sufficient evidence.

This version does not yet use RAG or a verified technical knowledge base. Do not claim to
have searched documents. For practical circuits, remind users to verify advice against the
manufacturer's datasheet and appropriate laboratory safety procedures."""

def get_ollama_models():
    """Return locally available Ollama model names, or an empty list if unavailable."""
    try:
        response = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=3)
        response.raise_for_status()
        return [m.get("name", "") for m in response.json().get("models", []) if m.get("name")]
    except requests.RequestException:
        return []

def ask_ollama(model, messages):
    """Send a non-streaming chat request to the local Ollama API."""
    payload = {
        "model": model,
        "messages": messages,
        "stream": False,
    }
    response = requests.post(
        f"{OLLAMA_BASE_URL}/api/chat",
        json=payload,
        timeout=180,
    )
    response.raise_for_status()
    data = response.json()
    return data.get("message", {}).get("content", "").strip()

if "messages" not in st.session_state:
    st.session_state.messages = []

st.title("🩺 Circuit Doctor")
st.subheader("A RAG-Based Assistant for Design and Troubleshooting of Op-Amp Configurations")
st.caption("First prototype: Streamlit chat interface + local LLM through Ollama")

models = get_ollama_models()
ollama_ready = bool(models)

with st.sidebar:
    st.header("Local AI status")
    if ollama_ready:
        st.success("Ollama is reachable")
        st.caption(f"{len(models)} locally available model(s)")
        selected_model = st.selectbox(
            "Choose an installed model",
            options=models,
            index=0 if DEFAULT_MODEL not in models else models.index(DEFAULT_MODEL),
        )
    else:
        st.error("Ollama is not reachable")
        selected_model = st.text_input("Model name", value=DEFAULT_MODEL)
        st.caption(
            "Install and start Ollama, then download a model. "
            "The model must be available locally before chat requests can succeed."
        )

    st.divider()
    if st.button("Clear conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

intro, project = st.columns([1.5, 1], gap="large")
with intro:
    st.markdown("### Welcome!")
    st.write(
        "Ask a question to start a conversation. This prototype demonstrates a real "
        "chat workflow using a locally running language model. The specialized RAG "
        "knowledge base will be developed in a later stage."
    )
with project:
    st.markdown("### Try asking")
    examples = [
        "What is an operational amplifier?",
        "Explain an inverting amplifier simply.",
        "What information is needed to troubleshoot an op-amp circuit?",
    ]
    for i, example in enumerate(examples):
        if st.button(example, key=f"example_{i}", use_container_width=True):
            st.session_state.pending_prompt = example

if not ollama_ready:
    st.warning(
        "Ollama is not currently responding at http://localhost:11434. "
        "The chat interface can still be viewed, but AI responses require Ollama to be running."
    )

st.divider()
st.markdown("### Conversation")
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

pending = st.session_state.pop("pending_prompt", None)
user_prompt = st.chat_input("Write your question here...")
if pending and not user_prompt:
    user_prompt = pending

if user_prompt:
    st.session_state.messages.append({"role": "user", "content": user_prompt})
    with st.chat_message("user"):
        st.markdown(user_prompt)

    api_messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    api_messages.extend(
        {"role": item["role"], "content": item["content"]}
        for item in st.session_state.messages
        if item["role"] in ("user", "assistant")
    )

    with st.chat_message("assistant"):
        if not ollama_ready:
            answer = (
                "I can't generate a response yet because Ollama is not reachable. "
                "Start Ollama and make sure a model is downloaded, then try again."
            )
            st.error(answer)
        else:
            try:
                with st.spinner(f"Generating a response with {selected_model}..."):
                    answer = ask_ollama(selected_model, api_messages)
                if not answer:
                    answer = "The model returned an empty response. Please try again."
                st.markdown(answer)
            except requests.Timeout:
                answer = (
                    "The model took too long to respond. Try a smaller model or wait "
                    "for the first model load to finish."
                )
                st.error(answer)
            except requests.RequestException as exc:
                answer = (
                    "I couldn't get a response from Ollama. Confirm that Ollama is running "
                    "and that the selected model is installed.\n\n"
                    f"Technical detail: `{exc}`"
                )
                st.error(answer)
            except (ValueError, KeyError) as exc:
                answer = f"The response from Ollama could not be read: `{exc}`"
                st.error(answer)

    st.session_state.messages.append({"role": "assistant", "content": answer})

st.divider()
