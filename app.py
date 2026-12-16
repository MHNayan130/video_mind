import html
import re
import time

import streamlit as st
from dotenv import load_dotenv

load_dotenv()   # MUST be before any core/ imports

from utils.audio_processor import process_input
from core.transcriber import transcribe_all
from core.summarizer import summarize, generate_title
from core.extractor import extract_action_items, extract_key_decisions, extract_questions
from core.rag_engine import build_rag_chain, ask_question


# ─── Page Config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Video Mind",
    page_icon="◼",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom CSS (Neo-Brutalism: paper, ink, one accent) ────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Archivo:wght@400;500;600;700;800;900&family=IBM+Plex+Mono:wght@400;500;600&display=swap');

:root {
    --paper:    #F3EFE6;   /* page background */
    --paper-2:  #E8E2D5;   /* sidebar, soft fills */
    --card:     #FFFDF8;   /* cards and inputs */
    --ink:      #141414;   /* text, borders, shadows */
    --muted:    #6B655B;   /* secondary text */
    --accent:   #E5482D;   /* the only colour: vermilion */
    --border:   2px solid var(--ink);
    --shadow:   5px 5px 0 var(--ink);
    --shadow-sm: 3px 3px 0 var(--ink);
    --sans: 'Archivo', 'Helvetica Neue', Arial, sans-serif;
    --mono: 'IBM Plex Mono', ui-monospace, 'Cascadia Mono', monospace;
}

/* ── Base ── */
html, body, .stApp, .stApp p, .stApp li, .stApp label,
.stApp input, .stApp textarea, .stApp button {
    font-family: var(--sans);
}
.stApp {
    background-color: var(--paper);
    background-image: radial-gradient(rgba(20, 20, 20, 0.07) 1px, transparent 1px);
    background-size: 22px 22px;
    color: var(--ink);
}
[data-testid="stHeader"]               { background: transparent; }
[data-testid="stAppDeployButton"]      { display: none; }
[data-testid="stHeaderActionElements"] { display: none; }
[data-testid="stMainBlockContainer"]   { max-width: 1180px; padding-top: 2.5rem; padding-bottom: 6rem; }
[data-testid="stMarkdownContainer"]    { color: var(--ink); }
[data-testid="stMarkdownContainer"] code {
    background: var(--paper-2); color: var(--ink);
    border: 1px solid var(--ink); border-radius: 0;
}
::selection { background: var(--accent); color: #fff; }

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: var(--paper-2);
    border-right: var(--border);
}
.side-brand {
    font-weight: 900; font-size: 1.55rem; letter-spacing: -0.04em;
    line-height: 1; text-transform: uppercase; margin-top: 0.25rem;
}
.side-brand span {
    display: inline-block; background: var(--accent); color: #fff;
    border: var(--border); padding: 0 0.3rem; margin-left: 0.3rem;
    box-shadow: var(--shadow-sm); transform: rotate(-2deg);
}
.side-sub, .side-label, .side-note { font-family: var(--mono); }
.side-sub {
    font-size: 0.68rem; letter-spacing: 0.16em; text-transform: uppercase;
    color: var(--muted); margin: 0.7rem 0 1.4rem;
}
.side-label {
    font-size: 0.68rem; font-weight: 600; letter-spacing: 0.16em;
    text-transform: uppercase; border-bottom: var(--border);
    padding-bottom: 0.35rem; margin: 1.4rem 0 0.8rem;
}
.side-note {
    font-size: 0.7rem; line-height: 1.6; color: var(--muted);
    border-left: 3px solid var(--ink); padding-left: 0.7rem; margin-top: 1.4rem;
}

/* ── Widget labels ── */
[data-testid="stWidgetLabel"] p {
    font-family: var(--mono) !important; font-size: 0.68rem !important;
    font-weight: 600 !important; letter-spacing: 0.14em; text-transform: uppercase;
    color: var(--ink) !important;
}

/* ── Inputs & selectbox ── */
[data-testid="stTextInputRootElement"],
[data-testid="stSelectbox"] [role="group"] {
    background: var(--card) !important;
    border: var(--border) !important;
    border-radius: 0 !important;
    box-shadow: var(--shadow-sm);
}
[data-testid="stTextInput"] input {
    color: var(--ink) !important; font-family: var(--mono) !important; font-size: 0.8rem !important;
}
[data-testid="stTextInput"] input::placeholder { color: #9A9387 !important; }
[data-testid="stTextInputRootElement"]:focus-within,
[data-testid="stSelectbox"] [role="group"]:focus-within {
    box-shadow: 3px 3px 0 var(--accent);
}
[data-testid="stSelectbox"] input { color: var(--ink) !important; font-size: 0.85rem !important; }
[role="listbox"] {
    background: var(--card) !important; border: var(--border) !important;
    border-radius: 0 !important; box-shadow: var(--shadow-sm);
}
[role="listbox"] [role="option"] { color: var(--ink); font-family: var(--sans); font-size: 0.85rem; border-radius: 0; }
[role="listbox"] [role="option"]:hover,
[role="listbox"] [role="option"][aria-selected="true"] { background: var(--paper-2) !important; }

/* ── Buttons ── */
.stButton > button, .stDownloadButton > button {
    background: var(--card); color: var(--ink);
    border: var(--border); border-radius: 0;
    box-shadow: var(--shadow-sm);
    transition: transform 0.08s ease, box-shadow 0.08s ease;
}
.stButton > button p, .stDownloadButton > button p {
    font-family: var(--sans); font-weight: 800; font-size: 0.78rem;
    letter-spacing: 0.06em; text-transform: uppercase;
}
.stButton > button:hover, .stDownloadButton > button:hover {
    transform: translate(-1px, -1px); box-shadow: 4px 4px 0 var(--ink);
    border-color: var(--ink); color: var(--ink); background: var(--card);
}
.stButton > button:active, .stDownloadButton > button:active {
    transform: translate(3px, 3px); box-shadow: 0 0 0 var(--ink);
}
.stButton > button:focus:not(:active), .stDownloadButton > button:focus:not(:active) {
    border-color: var(--ink); color: var(--ink);
}
.stButton > button[kind="primary"],
.stButton > button[kind="primary"]:hover,
.stButton > button[kind="primary"]:focus:not(:active) {
    background: var(--accent); color: #fff;
}
.stButton > button[kind="primary"] p { color: #fff !important; }

/* ── Masthead ── */
.kicker {
    font-family: var(--mono); font-size: 0.7rem; font-weight: 600;
    letter-spacing: 0.18em; text-transform: uppercase;
    display: flex; align-items: center; gap: 0.55rem;
}
.kicker::before {
    content: ""; width: 0.6rem; height: 0.6rem;
    background: var(--accent); border: 2px solid var(--ink);
}
.wordmark {
    font-weight: 900; text-transform: uppercase;
    font-size: clamp(2.8rem, 6.5vw, 5.2rem);
    letter-spacing: -0.045em; line-height: 0.92; margin: 0.9rem 0 0.2rem;
}
.wordmark span {
    display: inline-block; background: var(--accent); color: #fff;
    border: 3px solid var(--ink); box-shadow: var(--shadow);
    padding: 0 0.12em 0.04em; margin-left: 0.12em; transform: rotate(-1.5deg);
}
.tagline { font-size: 1.05rem; color: var(--muted); max-width: 560px; line-height: 1.55; margin: 1.1rem 0 1.6rem; }
.ticker {
    display: flex; flex-wrap: wrap; align-items: center;
    background: var(--ink); color: var(--paper);
    font-family: var(--mono); font-size: 0.7rem; letter-spacing: 0.14em; text-transform: uppercase;
    padding: 0.55rem 0.9rem; margin-bottom: 2.4rem;
}
.ticker span { padding: 0 0.9rem; border-left: 1px solid rgba(243, 239, 230, 0.35); }
.ticker span:first-child { padding-left: 0; border-left: none; color: var(--accent); font-weight: 600; }

/* ── Section headings ── */
.section-head { display: flex; align-items: center; gap: 0.8rem; margin: 2.6rem 0 1rem; }
.section-num {
    font-family: var(--mono); font-size: 0.72rem; font-weight: 600;
    background: var(--ink); color: var(--paper); padding: 0.2rem 0.45rem;
}
.section-title { font-weight: 900; font-size: 1.55rem; letter-spacing: -0.03em; text-transform: uppercase; }
.section-rule  { flex: 1; height: 2px; background: var(--ink); }

/* ── Cards (any st.container whose key starts with "card") ── */
[class*="st-key-card"] {
    background: var(--card);
    border: var(--border);
    box-shadow: var(--shadow);
    padding: 1.2rem 1.35rem 1rem;
}
/* cards side by side in st.columns get equal height */
[data-testid="stColumn"] [data-testid="stLayoutWrapper"]:has(> [class*="st-key-card"]) { flex: 1 1 auto; }
[data-testid="stColumn"] [class*="st-key-card"] { height: 100%; }
[class*="st-key-card"] h1, [class*="st-key-card"] h2, [class*="st-key-card"] h3,
[class*="st-key-card"] h4 {
    font-family: var(--sans); font-weight: 800; font-size: 1.02rem !important;
    letter-spacing: -0.01em; padding: 0.6rem 0 0.3rem !important;
}
[class*="st-key-card"] p, [class*="st-key-card"] li { font-size: 0.92rem; line-height: 1.65; }
.card-label {
    display: flex; align-items: center; gap: 0.6rem;
    font-family: var(--mono); font-size: 0.68rem; font-weight: 600;
    letter-spacing: 0.15em; text-transform: uppercase;
    border-bottom: var(--border); padding-bottom: 0.6rem; margin-bottom: 0.2rem;
}
.card-label .num { background: var(--ink); color: var(--paper); padding: 0.1rem 0.4rem; }
.card-label .num.hot { background: var(--accent); color: #fff; }

/* Session card */
.session-title {
    font-weight: 900; font-size: clamp(1.6rem, 3.2vw, 2.4rem);
    letter-spacing: -0.035em; line-height: 1.08; margin: 0.9rem 0 0.9rem;
}
.chips { display: flex; flex-wrap: wrap; gap: 0.5rem; margin-bottom: 0.4rem; }
.chip {
    font-family: var(--mono); font-size: 0.68rem; font-weight: 500;
    letter-spacing: 0.08em; text-transform: uppercase;
    border: 1.5px solid var(--ink); background: var(--paper); padding: 0.22rem 0.55rem;
}
.chip.ink { background: var(--ink); color: var(--paper); }

/* ── Pipeline steps (sidebar) ── */
.steps { border: var(--border); background: var(--card); box-shadow: var(--shadow-sm); }
.step {
    display: grid; grid-template-columns: 2rem 1fr auto; align-items: center;
    padding: 0.5rem 0.65rem; border-bottom: 1px solid var(--ink); font-size: 0.8rem;
}
.step:last-child { border-bottom: none; }
.step-num { font-family: var(--mono); font-size: 0.68rem; color: var(--muted); }
.step-label { font-weight: 600; }
.step-state {
    font-family: var(--mono); font-size: 0.6rem; font-weight: 600;
    letter-spacing: 0.12em; text-transform: uppercase;
    padding: 0.1rem 0.4rem; border: 1.5px solid var(--ink); min-width: 2.9rem; text-align: center;
}
.step-pending .step-state { color: var(--muted); border-color: #A8A196; }
.step-pending .step-label { color: var(--muted); }
.step-active  { background: #F8E1D9; }
.step-active  .step-state { background: var(--accent); color: #fff; animation: blink 1s steps(2, start) infinite; }
.step-done    .step-state { background: var(--ink); color: var(--paper); }
.step-failed  { background: #F8E1D9; }
.step-failed  .step-state { background: var(--card); color: var(--accent); border-color: var(--accent); }
@keyframes blink { to { opacity: 0.35; } }

/* ── Banners (running / done / error) ── */
.banner {
    display: flex; align-items: flex-start; gap: 0.8rem;
    border: var(--border); box-shadow: var(--shadow-sm); background: var(--card);
    padding: 0.75rem 0.9rem; font-size: 0.9rem; line-height: 1.5;
    margin-bottom: 1.2rem; word-break: break-word;
}
.banner-tag {
    font-family: var(--mono); font-size: 0.62rem; font-weight: 600; letter-spacing: 0.14em;
    text-transform: uppercase; padding: 0.15rem 0.45rem; flex-shrink: 0; margin-top: 0.1rem;
    background: var(--ink); color: var(--paper);
}
.banner-run   .banner-tag { background: var(--accent); color: #fff; animation: blink 1s steps(2, start) infinite; }
.banner-error { border-color: var(--accent); box-shadow: 3px 3px 0 var(--accent); }
.banner-error .banner-tag { background: var(--accent); color: #fff; }

/* ── Empty state ── */
.howto { display: grid; grid-template-columns: repeat(3, 1fr); gap: 1.4rem; }
.howto-card { background: var(--card); border: var(--border); box-shadow: var(--shadow); padding: 1.3rem 1.3rem 1.1rem; }
.howto-num {
    font-family: var(--mono); font-size: 0.72rem; font-weight: 600;
    display: inline-block; background: var(--ink); color: var(--paper); padding: 0.15rem 0.45rem;
}
.howto-card:nth-child(3) .howto-num { background: var(--accent); color: #fff; }
.howto-title { font-weight: 900; font-size: 1.25rem; letter-spacing: -0.02em; text-transform: uppercase; margin: 0.9rem 0 0.4rem; }
.howto-card p { font-size: 0.9rem; line-height: 1.6; color: var(--muted); margin: 0; }
.outputs { display: flex; flex-wrap: wrap; align-items: center; gap: 0.5rem; margin-top: 2rem; }
.outputs-label {
    font-family: var(--mono); font-size: 0.68rem; font-weight: 600;
    letter-spacing: 0.16em; text-transform: uppercase; margin-right: 0.4rem;
}
@media (max-width: 900px) { .howto { grid-template-columns: 1fr; } }

/* ── Transcript ── */
[data-testid="stExpander"] details {
    border: var(--border); border-radius: 0; background: var(--card); box-shadow: var(--shadow-sm);
}
[data-testid="stExpander"] summary p { font-weight: 700; font-size: 0.9rem; }
[data-testid="stExpander"] summary:hover { color: var(--accent); }
.transcript-label {
    font-family: var(--mono); font-size: 0.66rem; font-weight: 600; letter-spacing: 0.14em;
    text-transform: uppercase; border-bottom: var(--border); padding-bottom: 0.4rem; margin-bottom: 0.7rem;
}
.transcript-box {
    font-family: var(--mono); font-size: 0.8rem; line-height: 1.85; color: #2B2925;
    max-height: 360px; overflow-y: auto; white-space: pre-wrap; word-break: break-word;
    padding-right: 0.5rem;
}

/* ── Chat ── */
.chat-empty {
    border: 2px dashed var(--ink); background: rgba(255, 253, 248, 0.6);
    padding: 1.1rem 1.2rem; margin-bottom: 0.9rem; font-size: 0.92rem; color: var(--muted);
}
.chat-empty strong { color: var(--ink); }
.st-key-suggestions .stButton > button p { text-transform: none; letter-spacing: 0; font-weight: 700; font-size: 0.85rem; }
[data-testid="stChatMessage"] {
    background: var(--card); border: var(--border); border-radius: 0;
    box-shadow: var(--shadow-sm); padding: 0.9rem 1rem; margin-bottom: 0.9rem;
}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) { background: var(--paper-2); }
[data-testid="stChatMessageAvatarUser"], [data-testid="stChatMessageAvatarAssistant"] {
    border-radius: 0; border: 2px solid var(--ink);
}
[data-testid="stChatMessageAvatarUser"]      { background: var(--card); color: var(--ink); }
[data-testid="stChatMessageAvatarAssistant"] { background: var(--accent); color: #fff; }
[data-testid="stBottom"], [data-testid="stBottom"] > div { background: var(--paper); }
[data-testid="stChatInput"] {
    border: var(--border) !important; border-radius: 0 !important;
    background: var(--card) !important; box-shadow: var(--shadow-sm);
}
[data-testid="stChatInput"] > div { border-radius: 0 !important; background: var(--card) !important; border: none !important; }
[data-testid="stChatInput"] textarea { color: var(--ink) !important; font-size: 0.92rem !important; }
[data-testid="stChatInput"] textarea::placeholder { color: #9A9387 !important; }
[data-testid="stChatInputSubmitButton"] { border-radius: 0 !important; background: var(--ink) !important; color: var(--paper) !important; }
[data-testid="stChatInputSubmitButton"]:hover { background: var(--accent) !important; }

/* ── Spinner & scrollbars ── */
[data-testid="stSpinner"] p { font-family: var(--mono); font-size: 0.78rem; }
::-webkit-scrollbar { width: 8px; height: 8px; }
::-webkit-scrollbar-track { background: var(--paper-2); }
::-webkit-scrollbar-thumb { background: var(--ink); }
</style>
""", unsafe_allow_html=True)

# ─── Session State Init ──────────────────────────────────────────────────────────
for key, default in {
    "result": None,
    "chat_history": [],
    "processing": False,
    "pipeline_done": False,
    "pipeline_steps": {},
}.items():
    if key not in st.session_state:
        st.session_state[key] = default

# ─── Constants ──────────────────────────────────────────────────────────────────
# Shown in the dropdown; the value passed to transcribe_all() is still the key.
LANGUAGES = {
    "english":  "English · Whisper (local)",
    "hinglish": "Hinglish · Gemini Transcribe",
    "bangla":   "Bangla · Gemini Transcribe",
}

PIPELINE_STEPS = [
    ("audio",      "Audio processing"),
    ("transcript", "Transcription"),
    ("title",      "Title generation"),
    ("summary",    "Summarisation"),
    ("extract",    "Extraction"),
    ("rag",        "Chat index (RAG)"),
]

STATE_TEXT = {"pending": "Wait", "active": "Run", "done": "Done", "failed": "Fail"}

CHAT_SUGGESTIONS = [
    "What are the main points?",
    "Who is responsible for what?",
    "Summarise this in 3 lines.",
]

# ─── Helpers ────────────────────────────────────────────────────────────────────
def render_steps(target):
    """Draw the pipeline checklist into a placeholder (st.empty)."""
    rows = ""
    for i, (key, label) in enumerate(PIPELINE_STEPS, start=1):
        state = st.session_state.pipeline_steps.get(key, "pending")
        rows += (
            f'<div class="step step-{state}">'
            f'<span class="step-num">{i:02d}</span>'
            f'<span class="step-label">{label}</span>'
            f'<span class="step-state">{STATE_TEXT[state]}</span>'
            f'</div>'
        )
    target.markdown(f'<div class="steps">{rows}</div>', unsafe_allow_html=True)


def banner(kind: str, text: str) -> str:
    tag = {"run": "Running", "ok": "Done", "error": "Error"}[kind]
    return f'<div class="banner banner-{kind}"><span class="banner-tag">{tag}</span><span>{text}</span></div>'


def section_head(num: str, title: str):
    st.markdown(
        f'<div class="section-head"><span class="section-num">{num}</span>'
        f'<span class="section-title">{title}</span><span class="section-rule"></span></div>',
        unsafe_allow_html=True,
    )


def card_label(num: str, text: str, hot: bool = False) -> str:
    cls = "num hot" if hot else "num"
    return f'<div class="card-label"><span class="{cls}">{num}</span>{text}</div>'


def build_report(r: dict) -> str:
    """Everything the pipeline produced, as one Markdown file for download."""
    report = (
        f"# {r['title']}\n\n"
        f"## Summary\n\n{r['summary']}\n\n"
        f"## Action Items\n\n{r['action_items']}\n\n"
        f"## Key Decisions\n\n{r['key_decisions']}\n\n"
        f"## Open Questions\n\n{r['open_questions']}\n\n"
        f"## Transcript\n\n{r['transcript']}\n"
    )
    if has_original(r):
        report += f"\n## Original Transcript ({r['language'].capitalize()})\n\n{r['original_transcript']}\n"
    return report


def has_original(r: dict) -> bool:
    return bool(r.get("original_transcript")) and r["original_transcript"] != r["transcript"]


def file_slug(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")[:60] or "meeting"

# ─── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown(
        '<div class="side-brand">Video<span>Mind</span></div>'
        '<div class="side-sub">Meeting intelligence · control panel</div>',
        unsafe_allow_html=True,
    )

    st.markdown('<div class="side-label">Input</div>', unsafe_allow_html=True)
    source = st.text_input("YouTube URL or file path", placeholder="https://youtube.com/watch?v=…")

    language = st.selectbox("Language", list(LANGUAGES), index=0, format_func=lambda key: LANGUAGES[key])

    run_btn = st.button("Analyse video  →", type="primary", width="stretch")

    st.markdown('<div class="side-label">Pipeline</div>', unsafe_allow_html=True)
    status_box = st.empty()          # redrawn live while the pipeline runs
    render_steps(status_box)

    st.markdown(
        '<div class="side-note">English is transcribed on this computer with Whisper. '
        'Hinglish and Bangla are transcribed by Gemini Transcribe in their own language, '
        'then translated to English. '
        'Gemini writes the title, summary and answers.</div>',
        unsafe_allow_html=True,
    )

# ─── Masthead ───────────────────────────────────────────────────────────────────
st.markdown(
    '<div class="kicker">AI video &amp; meeting assistant</div>'
    '<div class="wordmark">Video<span>Mind</span></div>'
    '<div class="tagline">Turn any recording into a title, a summary, action items and decisions, '
    'then ask questions about what was said.</div>'
    '<div class="ticker"><span>Stack</span><span>Whisper</span><span>Gemini Transcribe</span>'
    '<span>Gemini</span><span>LangChain</span><span>Chroma</span></div>',
    unsafe_allow_html=True,
)

# ── Run Pipeline ────────────────────────────────────────────────────────────────
if run_btn:
    if not source.strip():
        st.markdown(banner("error", "Please enter a YouTube URL or a file path first."), unsafe_allow_html=True)
    else:
        st.session_state.pipeline_done = False
        st.session_state.result = None
        st.session_state.chat_history = []
        st.session_state.pipeline_steps = {}

        progress_placeholder = st.empty()

        def update_step(key, state):
            st.session_state.pipeline_steps[key] = state
            render_steps(status_box)

        try:
            progress_placeholder.markdown(
                banner("run", "Working on it. Follow each step in the sidebar — longer videos take a few minutes."),
                unsafe_allow_html=True,
            )

            update_step("audio", "active")
            chunks = process_input(source)
            update_step("audio", "done")

            update_step("transcript", "active")
            original_transcript, transcript = transcribe_all(chunks, language)
            update_step("transcript", "done")

            update_step("title", "active")
            title = generate_title(transcript)
            update_step("title", "done")

            update_step("summary", "active")
            summary = summarize(transcript)
            update_step("summary", "done")

            update_step("extract", "active")
            action_items  = extract_action_items(transcript)
            decisions     = extract_key_decisions(transcript)
            questions     = extract_questions(transcript)
            update_step("extract", "done")

            update_step("rag", "active")
            rag_chain = build_rag_chain(transcript)
            update_step("rag", "done")

            st.session_state.result = {
                "title": title,
                "original_transcript": original_transcript,
                "transcript": transcript,
                "summary": summary,
                "action_items": action_items,
                "key_decisions": decisions,
                "open_questions": questions,
                "rag_chain": rag_chain,
                "language": language,
            }
            st.session_state.pipeline_done = True
            progress_placeholder.markdown(banner("ok", "Analysis complete."), unsafe_allow_html=True)
            time.sleep(0.5)
            progress_placeholder.empty()
            st.rerun()

        except Exception as e:
            for k, _ in PIPELINE_STEPS:
                if st.session_state.pipeline_steps.get(k) == "active":
                    st.session_state.pipeline_steps[k] = "failed"
            render_steps(status_box)
            progress_placeholder.markdown(banner("error", html.escape(str(e))), unsafe_allow_html=True)

# ── Results ──────────────────────────────────────────────────────────────────────
if st.session_state.result:
    r = st.session_state.result
    title = r["title"].strip().strip('"*# ')
    word_count = len(r["transcript"].split())

    # Session card: title, facts, downloads
    with st.container(key="card-session"):
        st.markdown(
            card_label("●", "Session", hot=True)
            + f'<div class="session-title">{html.escape(title)}</div>'
            + '<div class="chips">'
            + f'<span class="chip ink">{LANGUAGES.get(r.get("language", "english"), "")}</span>'
            + f'<span class="chip">{word_count:,} words</span>'
            + (f'<span class="chip">{r["language"].capitalize()} + English</span>' if has_original(r) else '')
            + '<span class="chip">Chat ready</span>'
            + '</div>',
            unsafe_allow_html=True,
        )
        d1, d2, d3, _ = st.columns([1, 1, 1, 1], gap="small")
        with d1:
            st.download_button(
                "Report  .md", data=build_report({**r, "title": title}),
                file_name=f"{file_slug(title)}-report.md", mime="text/markdown",
                width="stretch", on_click="ignore",
            )
        with d2:
            st.download_button(
                "Transcript  .txt", data=r["transcript"],
                file_name=f"{file_slug(title)}-transcript.txt", mime="text/plain",
                width="stretch", on_click="ignore",
            )
        if has_original(r):
            with d3:
                st.download_button(
                    f"{r['language'].capitalize()}  .txt", data=r["original_transcript"],
                    file_name=f"{file_slug(title)}-transcript-{r['language']}.txt", mime="text/plain",
                    width="stretch", on_click="ignore",
                )

    # 01 — Summary
    section_head("01", "Summary")
    with st.container(key="card-summary"):
        st.markdown(card_label("A", "Overview"), unsafe_allow_html=True)
        st.markdown(r["summary"])

    # 02 — Action items | Key decisions | Open questions
    section_head("02", "Extracted")
    c1, c2, c3 = st.columns(3, gap="medium")
    for col, key, num, label in [
        (c1, "action_items",   "B", "Action items"),
        (c2, "key_decisions",  "C", "Key decisions"),
        (c3, "open_questions", "D", "Open questions"),
    ]:
        with col:
            with st.container(key=f"card-{key}"):
                st.markdown(card_label(num, label), unsafe_allow_html=True)
                st.markdown(r[key])

    # 03 — Transcript
    section_head("03", "Transcript")
    if has_original(r):
        original_name = r["language"].capitalize()
        with st.expander(f"Show both transcripts  ·  {original_name} original + English translation", expanded=False):
            t1, t2 = st.columns(2, gap="medium")
            with t1:
                st.markdown(
                    f'<div class="transcript-label">{original_name} · original</div>'
                    f'<div class="transcript-box">{html.escape(r["original_transcript"])}</div>',
                    unsafe_allow_html=True,
                )
            with t2:
                st.markdown(
                    '<div class="transcript-label">English · translation</div>'
                    f'<div class="transcript-box">{html.escape(r["transcript"])}</div>',
                    unsafe_allow_html=True,
                )
    else:
        with st.expander(f"Show full transcript  ·  {word_count:,} words", expanded=False):
            st.markdown(f'<div class="transcript-box">{html.escape(r["transcript"])}</div>', unsafe_allow_html=True)

    # 04 — Chat with the meeting (RAG)
    section_head("04", "Ask the video")

    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    picked = None
    if not st.session_state.chat_history:
        st.markdown(
            '<div class="chat-empty"><strong>Ask anything about this recording.</strong> '
            'Answers come only from the transcript. Try one of these, or type below.</div>',
            unsafe_allow_html=True,
        )
        with st.container(key="suggestions"):
            s_cols = st.columns(len(CHAT_SUGGESTIONS), gap="small")
            for s_col, suggestion in zip(s_cols, CHAT_SUGGESTIONS):
                with s_col:
                    if st.button(suggestion, width="stretch"):
                        picked = suggestion
    elif st.button("Clear chat", type="secondary"):
        st.session_state.chat_history = []
        st.rerun()

    question = st.chat_input("Ask a question about this video…") or picked

    if question:
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            with st.spinner("Searching the transcript…"):
                answer = ask_question(r["rag_chain"], question)
        st.session_state.chat_history.append({"role": "user",      "content": question})
        st.session_state.chat_history.append({"role": "assistant", "content": answer})
        st.rerun()

else:
    # Empty state
    st.markdown(
        '<div class="howto">'
        '<div class="howto-card"><span class="howto-num">01</span>'
        '<div class="howto-title">Paste a source</div>'
        '<p>A YouTube link, or the path to an audio or video file on this computer.</p></div>'
        '<div class="howto-card"><span class="howto-num">02</span>'
        '<div class="howto-title">Pick a language</div>'
        '<p>English runs locally on Whisper. Hinglish and Bangla are transcribed by Gemini, then translated to English.</p></div>'
        '<div class="howto-card"><span class="howto-num">03</span>'
        '<div class="howto-title">Analyse</div>'
        '<p>Press <strong>Analyse video</strong> in the sidebar and watch each step of the pipeline.</p></div>'
        '</div>'
        '<div class="outputs"><span class="outputs-label">You get</span>'
        '<span class="chip">Title</span><span class="chip">Summary</span>'
        '<span class="chip">Action items</span><span class="chip">Key decisions</span>'
        '<span class="chip">Open questions</span><span class="chip">Full transcript</span>'
        '<span class="chip ink">Chat with the video</span><span class="chip">Markdown export</span>'
        '</div>',
        unsafe_allow_html=True,
    )
