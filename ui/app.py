import httpx
import streamlit as st
from api_client import chat, decide, list_models

st.set_page_config(page_title="aie-local-llm", page_icon="🖥️")
st.title("aie-local-llm — local model tester")

if "history" not in st.session_state:
    st.session_state.history = []


def decision_page(model: str) -> None:
    """One typed question about a text: yes or no, pick one, or a rating."""
    kinds = {"Yes or no": "noul", "Pick one": "choice", "Rating": "score"}
    state = st.text_area("Text")
    kind = kinds[st.radio("Question type", list(kinds), horizontal=True)]
    instructions = st.text_input("Question")
    lines = []
    if kind != "noul":
        label = "Options, one `name: description` per line" if kind == "choice" else "Levels"
        help_text = None if kind == "choice" else "One per line, lowest first."
        lines = [
            ln.strip() for ln in st.text_area(label, help=help_text).splitlines() if ln.strip()
        ]
    if not st.button("Ask"):
        return
    question: dict[str, object] = {"type": kind, "instructions": instructions}
    if kind == "choice":
        pairs = (line.partition(":") for line in lines)
        question["criteria"] = {name.strip(): text.strip() or name for name, _, text in pairs}
    elif kind == "score":
        question["criteria"] = lines
    if not state or not instructions or (kind != "noul" and len(lines) < 2):
        st.error("Give a text, a question and, for pick one or rating, at least two lines.")
        return
    try:
        st.json(decide(model, state, question))
    except httpx.HTTPError as exc:
        st.error(f"Request failed: {exc}")


def chat_page(model: str) -> None:
    for message in st.session_state.history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
    question = st.chat_input("Ask a question")
    if not question:
        return
    st.session_state.history.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        try:
            answer = chat(model, st.session_state.history)
        except httpx.HTTPError as exc:
            st.error(f"Request failed: {exc}")
            return
        st.markdown(answer)
        st.session_state.history.append({"role": "assistant", "content": answer})


with st.sidebar:
    st.header("Model")
    try:
        models = list_models()
    except httpx.HTTPError as exc:
        models = {}
        st.error(f"Could not reach the API: {exc}")
    model = st.selectbox("Model", list(models)) if models else None

if model is None:
    st.info("No chat or decision model is running. Start one, then reload the page.")
elif models[model] == "decision":
    decision_page(model)
else:
    chat_page(model)
