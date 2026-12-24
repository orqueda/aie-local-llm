import httpx
import streamlit as st
from api_client import chat, list_models

st.set_page_config(page_title="aie-local-llm", page_icon="🖥️")
st.title("aie-local-llm — local LLM tester")

if "history" not in st.session_state:
    st.session_state.history = []

with st.sidebar:
    st.header("Engine")
    try:
        models = list_models()
    except httpx.HTTPError as exc:
        models = []
        st.error(f"Could not reach the API: {exc}")
    model = st.selectbox("Model", models) if models else None

for message in st.session_state.history:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

question = st.chat_input("Ask a question")
if question:
    if model is None:
        st.error("No model available. Is the engine running and the API reachable?")
    else:
        st.session_state.history.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        messages = [{"role": m["role"], "content": m["content"]} for m in st.session_state.history]
        with st.chat_message("assistant"):
            try:
                response = chat(model, messages)
                answer = response["choices"][0]["message"]["content"]
                st.markdown(answer)
                st.session_state.history.append({"role": "assistant", "content": answer})
            except httpx.HTTPError as exc:
                st.error(f"Request failed: {exc}")
