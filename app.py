import os
import base64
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


def robot_image_src():
    """Embed the robot picture in the page. Returns None if the file is missing."""
    if os.path.exists("robot.png"):
        with open("robot.png", "rb") as f:
            return "data:image/png;base64," + base64.b64encode(f.read()).decode()
    return None


ROBOT_SRC = robot_image_src()
if ROBOT_SRC:
    ROBOT_HTML = f'<img src="{ROBOT_SRC}" alt="Athena">'
else:
    ROBOT_HTML = '<span class="robot-emoji">🤖</span>'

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
.block-container {max-width: 860px; padding-top: 1.5rem; padding-bottom: 60px;}

.hero {text-align: center; padding: 8px 0 4px 0;}
.hero h1 {color: #ffffff; font-size: 44px; font-weight: 800; margin: 0; letter-spacing: -0.5px;}
.hero h1 span {color: #5eead4;}
.hero p {color: #cbd5e1; font-size: 16px; margin-top: 8px;}

.examples-note {color: #e2e8f0; text-align: center; margin-top: 12px; font-size: 14px;}
div.stButton > button {background: rgba(255,255,255,0.10); color: #ffffff; border: 1px solid rgba(255,255,255,0.35); border-radius: 12px;}
div.stButton > button:hover {border-color: #5eead4; color: #5eead4;}

/* Chat box: sits just above the input bar, parchment style */
.st-key-chat_box {
    position: fixed; bottom: 120px; left: 50%; transform: translateX(-50%);
    width: min(880px, 94vw); z-index: 998;
    background: linear-gradient(180deg, #f7f1e3 0%, #e9dcc0 100%);
    border: 2px solid #b08d57; border-radius: 18px;
    box-shadow: 0 10px 30px rgba(0,0,0,0.35); padding: 10px 14px;
}
.st-key-chat_box [data-testid="stChatMessage"] {background: rgba(255,255,255,0.85); border-radius: 14px; padding: 10px 14px; margin-bottom: 10px; color: #1f2937;}
.st-key-chat_box [data-testid="stChatMessage"] p, .st-key-chat_box [data-testid="stChatMessage"] li {color: #1f2937;}
.chat-hint {color: #6b5a3c; text-align: center; font-style: italic; padding: 40px 0;}

/* Input bar fixed at the bottom */
.st-key-dock {
    position: fixed; bottom: 22px; left: 50%; transform: translateX(-50%);
    width: min(880px, 94vw); z-index: 999;
    background: rgba(255,255,255,0.97); border-radius: 24px;
    box-shadow: 0 12px 34px rgba(0,0,0,0.35); padding: 10px 14px;
    border-top: 3px solid #14b8a6;
}
.robot-badge {
    width: 66px; height: 66px; border-radius: 50%;
    background: #0b2d55; border: 3px solid #14b8a6;
    display: flex; align-items: center; justify-content: center; overflow: hidden;
}
.robot-badge img {width: 100%; height: 100%; object-fit: contain;}
.robot-emoji {font-size: 34px;}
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

# Heading
st.markdown(
    '<div class="hero"><h1>Welcome to <span>Athena</span></h1>'
    '<p>Your internal IT and office assistant. Type or speak your question below.</p></div>',
    unsafe_allow_html=True,
)

if not st.session_state.history:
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
else:
    if st.button("Clear chat"):
        st.session_state.history = []
        st.rerun()

# The input bar: robot, text box, microphone, send button
with st.container(key="dock"):
    c_bot, c_text, c_mic, c_send = st.columns([1.4, 6, 3, 1], vertical_alignment="center")
    with c_bot:
        st.markdown(f'<div class="robot-badge">{ROBOT_HTML}</div>', unsafe_allow_html=True)
    with c_text:
        st.text_input(
            "Question",
            key="question_text",
            placeholder="Type your question to Athena...",
            label_visibility="collapsed",
            on_change=submit_text,
        )
    with c_mic:
        recording = st.audio_input("Speak", label_visibility="collapsed")
    with c_send:
        st.button("➤", key="send_btn", on_click=submit_text)

# A new voice recording becomes the pending question
if recording is not None:
    audio_bytes = recording.getvalue()
    digest = hashlib.md5(audio_bytes).hexdigest()
    if digest != st.session_state.get("last_recording"):
        st.session_state.last_recording = digest
        st.session_state.pending = transcribe(audio_bytes)

# Answer the pending question before drawing the chat box, so it appears at once
question = st.session_state.pending
st.session_state.pending = None
if question:
    with st.spinner("Athena is working on it..."):
        answer = ask_athena(question)
    st.session_state.history.append({"q": question, "a": answer})

# Chat box above the input bar. Newest exchange is at the top, so it shows without scrolling.
with st.container(key="chat_box", height=340):
    if not st.session_state.history:
        st.markdown('<p class="chat-hint">Your conversation with Athena will appear here.</p>', unsafe_allow_html=True)
    for item in reversed(st.session_state.history):
        with st.chat_message("user", avatar="🧑‍💼"):
            st.write(item["q"])
        with st.chat_message("assistant", avatar="🤖"):
            st.write(item["a"])
