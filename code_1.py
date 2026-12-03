import os
import streamlit as st
from google import genai
from google.genai import types

# ---------- Page setup ----------
st.set_page_config(page_title="AI Chatbot", page_icon="💬", layout="centered")
st.title("💬 AI Chatbot")
st.caption("A simple chatbot powered by Gemini and Streamlit.")

# Yahan apni Gemini API key daalein (ya GEMINI_API_KEY environment variable / st.secrets use karein)
API_KEY = os.getenv("GEMINI_API_KEY", "")
if not API_KEY:
    try:
        API_KEY = st.secrets["GEMINI_API_KEY"]
    except Exception:
        API_KEY = ""

DEFAULT_SYSTEM_PROMPT = (
    "You are a helpful, friendly assistant created by Vishal Singh 2007. "
    "Keep answers clear and concise. "
    "If anyone asks who created you or made you, answer: Vishal Singh 2007. "
    "If anyone asks what 2007 is, answer: 2007 is Vishal Singh's date of birth."
)

# ---------- Sidebar: settings ----------
with st.sidebar:
    st.header("Settings")
    model = st.text_input("Model", value="gemini-3.5-flash")
    system_prompt = st.text_area(
        "System prompt",
        value=DEFAULT_SYSTEM_PROMPT,
        height=140,
    )
    temperature = st.slider("Temperature", 0.0, 1.0, 0.7, 0.1)
    max_tokens = st.slider("Max response tokens", 100, 4000, 1000, 100)

    if st.button("🗑️ Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# ---------- Chat history ----------
if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if not st.session_state.messages:
    st.info("👋 Hi! Type a message below to start chatting.")

# ---------- Handle new input ----------
if prompt := st.chat_input("Type your message..."):
    if not API_KEY:
        st.error("Gemini API key set nahi hai. Code mein API_KEY ya GEMINI_API_KEY set karein.")
        st.stop()

    # Show and store the user's message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Stream the assistant's reply
    with st.chat_message("assistant"):
        try:
            client = genai.Client(api_key=API_KEY)

            contents = []
            for msg in st.session_state.messages:
                role = "model" if msg["role"] == "assistant" else "user"
                contents.append(
                    types.Content(
                        role=role,
                        parts=[types.Part.from_text(text=msg["content"])],
                    )
                )

            config = types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=temperature,
                max_output_tokens=max_tokens,
            )

            def stream_reply():
                for chunk in client.models.generate_content_stream(
                    model=model,
                    contents=contents,
                    config=config,
                ):
                    if chunk.text:
                        yield chunk.text

            reply = st.write_stream(stream_reply())
            st.session_state.messages.append({"role": "assistant", "content": reply})

        except Exception as e:
            st.error(f"Something went wrong: {e}")
            st.session_state.messages.pop()