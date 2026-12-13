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

REPO_IMAGES = "https://raw.githubusercontent.com/SunnyGupta04/Athena/main/"
ROBOT_URL = REPO_IMAGES + "robot.png"
BACKGROUND_URL = REPO_IMAGES + "background.png"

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

CSS = """
<style>
#MainMenu, footer, [data-testid="stHeader"], [data-testid="stToolbar"] {display: none !important;}
.stApp {
    background: linear-gradient(135deg, rgba(245,247,248,0.92) 0%, rgba(185,230,236,0.92) 100%), url("BACKGROUND_URL") center / cover fixed;
    font-family: "Segoe UI", Arial, sans-serif;
}
.block-container {max-width: 860px; padding-top: 1.5rem; padding-bottom: 7rem;}

.athena-hero {padding: 10px 4px 18px 4px;}
.athena-hero h1 {font-size: 46px; font-weight: 800; color: #1e293b; margin: 0; letter-spacing: -1px;}
.athena-hero .dot {color: #0ea5b7;}
.athena-hero .tag {font-size: 13px; letter-spacing: 3px; color: #0f766e; text-transform: uppercase; margin-top: 4px; font-weight: 600;}
.athena-hero .desc {color: #475569; font-size: 15px; margin-top: 10px; line-height: 1.5;}

[data-testid="stChatMessage"] {background: rgba(255,255,255,0.92); border-radius: 14px; padding: 12px 16px; box-shadow: 0 1px 4px rgba(0,0,0,0.06); margin-bottom: 10px;}
.empty {text-align: center; color: #475569; padding: 18px 0 8px 0;}

/* Round robot button in the bottom-right corner */
.st-key-voice_fab {position: fixed; right: 28px; bottom: 28px; z-index: 1000; width: auto;}
.st-key-voice_fab button {
    width: 96px; height: 96px; border-radius: 50%; border: 3px solid white;
    background: #ffffff url("ROBOT_URL") center / 80% no-repeat;
    box-shadow: 0 8px 22px rgba(14,116,144,0.35);
}
.st-key-voice_fab button:hover {transform: scale(1.06);}
.st-key-voice_fab button p {color: transparent !important; font-size: 0 !important;}
</style>
"""
CSS = CSS.replace("BACKGROUND_URL", BACKGROUND_URL).replace("ROBOT_URL", ROBOT_URL)
st.markdown(CSS, unsafe_allow_html=True)

# Title block, styled like the reference design
st.markdown(
    '<div class="athena-hero">'
    '<h1>Athena<span class="dot">.</span></h1>'
    '<div class="tag">Internal IT Support Assistant</div>'
    '<div class="desc">Ask questions, draft and review emails, check sentiment, and find official links.</div>'
    '</div>',
    unsafe_allow_html=True,
)

# Robot button in the bottom-right corner. Clicking it opens the voice panel.
with st.container(key="voice_fab"):
    with st.popover("Athena"):
        st.image(ROBOT_URL, width=120)
        st.markdown("**Athena Voice Assistant**")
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
