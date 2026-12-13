import os
import hashlib
import streamlit as st
import chromadb
from dotenv import load_dotenv
from groq import Groq
from ddgs import DDGS

try:
    from audio_recorder_streamlit import audio_recorder
    HAS_AUTO_STOP = True
except ImportError:
    HAS_AUTO_STOP = False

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

# Athena's robot picture. If robot.png is missing, the 🤖 emoji is shown instead.
ROBOT_FILE = "robot.png"
HAS_ROBOT = os.path.exists(ROBOT_FILE)

# Seconds of silence after speaking before the recording stops by itself
SILENCE_SECONDS = 8.0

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


def submit_text():
    """Move the typed question into the pending slot and clear the box."""
    text = st.session_state.get("question_text", "").strip()
    if text:
        st.session_state.pending = text
    st.session_state.question_text = ""


def ask_athena(question):
    """Find context, search the web if needed, and get Athena's answer."""
    results = collection.query(query_texts=[question], n_results=3)
    context = "\n\n".join(results["documents"][0])
    needs_web = any(word in question.lower() for word in WEB_WORDS)
    web_context = web_search(question) if needs_web else "No web search was needed."
    prompt = (ROLE
              + "\n\nCompany document context:\n" + context
              + "\n\nWeb search results:\n" + web_context
              + "\n\nUser request:\n" + question)
    reply = client.chat.completions.create(model="openai/gpt-oss-120b", messages=[{"role": "user", "content": prompt}])
    return reply.choices[0].message.content


st.set_page_config(page_title="Athena - Internal IT Assistant", page_icon="🤖", layout="centered", initial_sidebar_state="collapsed")

st.markdown("""
<style>
#MainMenu, footer, [data-testid="stHeader"], [data-testid="stToolbar"] {display: none !important;}
.stApp {
    min-height: 100vh;
    background:
        radial-gradient(circle at 12% 8%, rgba(45,212,191,0.28), transparent 38%),
        radial-gradient(circle at 88% 92%, rgba(56,189,248,0.30), transparent 42%),
        linear-gradient(160deg, #06152e 0%, #0b2d55 55%, #0e4f6e 100%);
    font-family: "Segoe UI", Arial, sans-serif;
}
.block-container {padding-top: 0; padding-bottom: 0; max-width: 100%;}

/* Fixed top area: heading and example questions always visible */
.st-key-top_area {
    position: fixed; top: 0; left: 50%; transform: translateX(-50%);
    width: min(860px, 94vw); z-index: 997;
    padding: 22px 0 6px 0;
}
.hero {text-align: center;}
.hero h1 {color: #ffffff; font-size: 44px; font-weight: 800; margin: 0; letter-spacing: -0.5px;}
.hero h1 span {color: #5eead4;}
.hero p {color: #cbd5e1; font-size: 16px; margin-top: 8px;}
.examples-note {color: #e2e8f0; text-align: center; margin: 12px 0 6px 0; font-size: 14px;}
.st-key-top_area div.stButton > button {background: rgba(255,255,255,0.10); color: #ffffff; border: 1px solid rgba(255,255,255,0.35); border-radius: 12px;}
.st-key-top_area div.stButton > button:hover {border-color: #5eead4; color: #5eead4;}

/* Chat box: fills the space between the top area and the input bar, scrolls inside itself */
.st-key-chat_box {
    position: fixed; top: 300px; bottom: 112px; left: 50%; transform: translateX(-50%);
    width: min(760px, 92vw); z-index: 998; overflow-y: auto;
    background: linear-gradient(180deg, #f7f1e3 0%, #e9dcc0 100%);
    border: 2px solid #b08d57; border-radius: 18px;
    box-shadow: 0 10px 30px rgba(0,0,0,0.35); padding: 12px 16px;
}
.st-key-chat_box [data-testid="stChatMessage"] {background: rgba(255,255,255,0.88); border-radius: 12px; padding: 8px 12px; margin-bottom: 8px; color: #1f2937;}
.st-key-chat_box [data-testid="stChatMessage"] p, .st-key-chat_box [data-testid="stChatMessage"] li {color: #1f2937; font-size: 14px;}

/* Input bar fixed at the bottom */
.st-key-dock {
    position: fixed; bottom: 22px; left: 50%; transform: translateX(-50%);
    width: min(880px, 94vw); z-index: 999;
    background: rgba(255,255,255,0.97); border-radius: 24px;
    box-shadow: 0 12px 34px rgba(0,0,0,0.35); padding: 10px 14px;
    border-top: 3px solid #14b8a6;
}
.bot-icon {font-size: 30px; text-align: center; line-height: 1;}
.st-key-dock img {width: 52px !important; height: auto; border-radius: 50%;}
.st-key-dock [data-testid="stTextInput"] input {background: #f1f5f9; border: none; border-radius: 999px; color: #0f172a;}
.st-key-dock .st-key-send_btn button {
    background: #14b8a6 !important; color: #ffffff !important; border: none !important;
    border-radius: 50% !important; width: 44px !important; height: 44px !important;
    min-height: 44px !important; padding: 0 !important; font-size: 18px !important;
}
.st-key-dock .st-key-send_btn button:hover {background: #0d9488 !important; color: #ffffff !important;}
</style>
""", unsafe_allow_html=True)

if "history" not in st.session_state:
    st.session_state.history = []
if "pending" not in st.session_state:
    st.session_state.pending = None

# Top area: heading, example questions, and clear button. Always visible.
with st.container(key="top_area"):
    st.markdown(
        '<div class="hero"><h1>Welcome to <span>Athena</span></h1>'
        '<p>Your internal IT and office assistant. Type or speak your question below.</p></div>',
        unsafe_allow_html=True,
    )
    st.markdown('<p class="examples-note">Try one of these:</p>', unsafe_allow_html=True)
    examples = [
        "How do I move a mailbox to a new database?",
        "What does a batch move command do?",
        "How do I check the status of a move request?",
    ]
    cols = st.columns(3)
    for i, (col, example) in enumerate(zip(cols, examples)):
        if col.button(example, use_container_width=True, key=f"ex_{i}"):
            st.session_state.pending = example
    if st.session_state.history:
        if st.button("Clear chat"):
            st.session_state.history = []
            st.rerun()

# The input bar: robot picture, text box, voice recorder, send button
audio_bytes = None
with st.container(key="dock"):
    c_bot, c_text, c_mic, c_send = st.columns([1, 6, 2, 1], vertical_alignment="center")
    with c_bot:
        if HAS_ROBOT:
            st.image(ROBOT_FILE, width=52)
        else:
            st.markdown('<div class="bot-icon">🤖</div>', unsafe_allow_html=True)
    with c_text:
        st.text_input(
            "Question",
            key="question_text",
            placeholder="Type your question to Athena...",
            label_visibility="collapsed",
            on_change=submit_text,
        )
    with c_mic:
        if HAS_AUTO_STOP:
            audio_bytes = audio_recorder(
                text="",
                recording_color="#ef4444",
                neutral_color="#14b8a6",
                icon_name="microphone",
                icon_size="2x",
                pause_threshold=SILENCE_SECONDS,
                key="voice_recorder",
            )
        else:
            recording = st.audio_input("Speak", label_visibility="collapsed")
            audio_bytes = recording.getvalue() if recording is not None else None
    with c_send:
        st.button("➤", key="send_btn", on_click=submit_text)

if not HAS_AUTO_STOP:
    st.caption("Auto-stop after silence is not active yet. Install audio-recorder-streamlit and restart the app.")

if audio_bytes:
    digest = hashlib.md5(audio_bytes).hexdigest()
    if digest != st.session_state.get("last_recording"):
        st.session_state.last_recording = digest
        st.session_state.pending = transcribe(audio_bytes)

question = st.session_state.pending
st.session_state.pending = None
if question:
    with st.spinner("Athena is working on it..."):
        answer = ask_athena(question)
    st.session_state.history.append({"q": question, "a": answer})

# Chat box appears after the first question, newest answer at the top
if st.session_state.history:
    with st.container(key="chat_box"):
        for item in reversed(st.session_state.history):
            with st.chat_message("user", avatar="🧑‍💼"):
                st.write(item["q"])
            with st.chat_message("assistant", avatar="🤖"):
                st.write(item["a"])
