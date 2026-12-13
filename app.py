import os
import hashlib
import streamlit as st
import chromadb
from dotenv import load_dotenv
from groq import Groq
from ddgs import DDGS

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

ROLE = """You are Athena, an internal IT and office assistant with the skills of a senior support engineer.
You can:
1. Answer IT questions using the company document context.
2. Draft professional emails when asked. Only write drafts; never claim an email was sent.
3. Review an email the user pastes: summarize it, list action items, and point out risks or unclear parts.
4. Check the sentiment of an email or message (positive, neutral, negative, or urgent) and suggest a tone for the reply.
5. Share public, official documentation links from the web search results, with a one-line explanation of each. Only use links that appear in the web results or the company context. Never invent links.
Give clear numbered steps for any procedure. Warn the user before any command that changes a live system, and recommend confirming with the IT team first.
If the answer is not in the context or the web results, say you do not know."""

WEB_WORDS = ["link", "search", "public", "official", "website", "web", "latest", "documentation", "docs", "reference", "download"]


def web_search(query):
    """Search the web and return a short list of results with links."""
    try:
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=4))
        return "\n".join(f"- {r['title']}: {r['href']} ({r['body']})" for r in results)
    except Exception:
        return "Web search is not available right now."


def transcribe(audio_bytes):
    """Turn a voice recording into text using Whisper."""
    result = client.audio.transcriptions.create(
        file=("question.wav", audio_bytes),
        model="whisper-large-v3-turbo",
    )
    return result.text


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

# Header bar with the Athena name
st.markdown('<div class="athena-header"><div class="athena-logo">A</div><div><p class="athena-title">Athena</p><p class="athena-sub">Internal IT Support Assistant</p></div><div class="athena-status">● Online</div></div>', unsafe_allow_html=True)

# Robot button in the bottom-right corner. Clicking it opens the voice panel.
with st.container(key="voice_fab"):
    with st.popover("🤖"):
        st.markdown("**🎙️ Athena Voice Assistant**")
        st.caption("Click record, speak your question, then click stop.")
        recording = st.audio_input("Record your question", label_visibility="collapsed")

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

    needs_web = any(word in question.lower() for word in WEB_WORDS)
    web_context = web_search(question) if needs_web else "No web search was needed."

    prompt = (ROLE
              + "\n\nCompany document context:\n" + context
              + "\n\nWeb search results:\n" + web_context
              + "\n\nUser request:\n" + question)

    with st.chat_message("assistant", avatar="🤖"):
        with st.spinner("Athena is working on it..."):
            reply = client.chat.completions.create(model="openai/gpt-oss-120b", messages=[{"role": "user", "content": prompt}])
            answer = reply.choices[0].message.content
        st.write(answer)

    st.session_state.messages.append({"role": "assistant", "content": answer})
