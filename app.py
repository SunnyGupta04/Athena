import os
import hashlib
import streamlit as st
import chromadb
from dotenv import load_dotenv
from groq import Groq

load_dotenv()

# On Streamlit Community Cloud, the key comes from the app's Secrets settings
if "GROQ_API_KEY" in st.secrets:
    os.environ["GROQ_API_KEY"] = st.secrets["GROQ_API_KEY"]

# Build the search index the first time the app starts on a new server
if not os.path.exists("athena_db"):
    import build_index

client = Groq(api_key=os.getenv("GROQ_API_KEY"))
db = chromadb.PersistentClient(path="athena_db")
collection = db.get_collection(name="athena_docs")

st.set_page_config(page_title="Athena - Internal IT Assistant", page_icon="🤖", layout="centered", initial_sidebar_state="collapsed")

st.markdown("""
<style>
#MainMenu, footer, [data-testid="stHeader"], [data-testid="stToolbar"] {display: none !important;}
.stApp {background: #f1f5f9; font-family: "Segoe UI", Arial, sans-serif;}
.block-container {max-width: 860px; padding-top: 1.2rem; padding-bottom: 7rem;}
.athena-header {background: linear-gradient(90deg, #0b2a5b, #1e4fa3); color: white; padding: 18px 24px; border-radius: 14px; display: flex; align-items: center; gap: 16px; box-shadow: 0 4px 14px rgba(11,42,91,0.25); margin-bottom: 18px;}
.athena-logo {width: 48px; height: 48px; border-radius: 50%; background: white; color: #0b2a5b; display: flex; align-items: center; justify-content: center; font-weight: 800; font-size: 22px;}
.athena-title {font-size: 22px; font-weight: 700; margin: 0;}
.athena-sub {font-size: 13px; opacity: 0.85; margin: 0;}
.athena-status {margin-left: auto; background: #22c55e; color: white; padding: 4px 12px; border-radius: 999px; font-size: 12px; font-weight: 600;}
[data-testid="stChatMessage"] {background: white; border-radius: 14px; padding: 12px 16px; box-shadow: 0 1px 4px rgba(0,0,0,0.06); margin-bottom: 10px;}
.empty {text-align: center; color: #475569; padding: 18px 0 8px 0;}
.st-key-voice_fab {position: fixed; right: 28px; bottom: 28px; z-index: 1000; width: auto;}
.st-key-voice_fab button {width: 68px; height: 68px; border-radius: 50%; background: linear-gradient(135deg, #1e4fa3, #0b2a5b); color: white; font-size: 32px; border: none; box-shadow: 0 6px 18px rgba(11,42,91,0.4);}
.st-key-voice_fab button:hover {transform: scale(1.06); color: white;}
.st-key-voice_fab button p {font-size: 32px; margin: 0;}
</style>
""", unsafe_allow_html=True)


def spoken_summary(answer):
    """Ask the model for a short spoken version of the answer, under the voice limit."""
    request = ("Summarize the answer below for a spoken reply. Use at most two short sentences, "
               "plain words, and no commands or code. Keep it under 180 characters.\n\n" + answer)
    reply = client.chat.completions.create(model="openai/gpt-oss-120b", messages=[{"role": "user", "content": request}])
    return reply.choices[0].message.content.strip()[:190]


def speak(text):
    """Turn a short text into one audio clip using the Orpheus voice."""
    response = client.audio.speech.create(
        model="canopylabs/orpheus-v1-english",
        voice="hannah",
        input=text,
        response_format="wav",
    )
    return response.read()


def transcribe(audio_bytes):
    """Turn a voice recording into text using Whisper."""
    result = client.audio.transcriptions.create(
        file=("question.wav", audio_bytes),
        model="whisper-large-v3-turbo",
    )
    return result.text


# Header bar with the Athena name
st.markdown('<div class="athena-header"><div class="athena-logo">A</div><div><p class="athena-title">Athena</p><p class="athena-sub">Internal IT Support Assistant</p></div><div class="athena-status">● Online</div></div>', unsafe_allow_html=True)

# Robot button in the bottom-right corner. Clicking it opens the voice panel.
with st.container(key="voice_fab"):
    with st.popover("🤖"):
        st.markdown("**🎙️ Athena Voice Assistant**")
        st.caption("Click record, speak your question, then click stop.")
        recording = st.audio_input("Record your question", label_visibility="collapsed")
        speak_answers = st.checkbox("Speak answers aloud", value=True)

voice_question = None
if recording is not None:
    audio_bytes = recording.getvalue()
    digest = hashlib.md5(audio_bytes).hexdigest()
    if digest != st.session_state.get("last_recording"):
        st.session_state.last_recording = digest
        voice_question = transcribe(audio_bytes)

if "messages" not in st.session_state:
    st.session_state.messages = []

if st.session_state.messages and st.button("Clear chat"):
    st.session_state.messages = []
    st.rerun()

clicked = None
examples = [
    "How do I move a mailbox to a new database?",
    "What does a batch move command do?",
    "How do I check the status of a move request?",
]

if not st.session_state.messages:
    st.markdown('<div class="empty"><h3>Welcome to Athena</h3>Ask a question about the company IT documents, or choose an example below.</div>', unsafe_allow_html=True)
    cols = st.columns(3)
    for col, example in zip(cols, examples):
        if col.button(example, use_container_width=True):
            clicked = example

for msg in st.session_state.messages:
    with st.chat_message(msg["role"], avatar="🧑‍💼" if msg["role"] == "user" else "🤖"):
        st.write(msg["content"])

typed_question = st.chat_input("Type your question to Athena...")
question = typed_question or voice_question or clicked

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user", avatar="🧑‍💼"):
        st.write(question)

    results = collection.query(query_texts=[question], n_results=3)
    context = "\n\n".join(results["documents"][0])
    rules = "Answer using only the context below. If the answer is not in the context, say you do not know. If your answer includes commands that change a live system, warn the user to confirm with their IT team before running them."
    prompt = rules + "\n\nContext:\n" + context + "\n\nQuestion: " + question

    with st.chat_message("assistant", avatar="🤖"):
        with st.spinner("Athena is thinking..."):
            reply = client.chat.completions.create(model="openai/gpt-oss-120b", messages=[{"role": "user", "content": prompt}])
            answer = reply.choices[0].message.content
        st.write(answer)
        if speak_answers:
            with st.spinner("Athena is speaking..."):
                summary = spoken_summary(answer)
                st.caption("Spoken summary: " + summary)
                st.audio(speak(summary), format="audio/wav", autoplay=True)

    st.session_state.messages.append({"role": "assistant", "content": answer})
