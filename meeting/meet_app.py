import html
import time

import streamlit as st
from dotenv import load_dotenv

load_dotenv()

from utils.audio_processor import process_input
from core.transcriber import transcribe_all
from core.summarizer import summarize, generate_title
from core.extractor import extract_action_items, extract_key_decisions, extract_questions
from core.rag_engine import build_rag_chain, ask_question
from core.vector_store import load_vector_store
from meeting import recorder, joiner


st.set_page_config(page_title="Video Mind · Meetings", page_icon="◼", layout="wide")

with open("meeting/style.css", encoding="utf-8") as file:
    st.markdown(f"<style>{file.read()}</style>", unsafe_allow_html=True)

for key, default in {"meet_result": None, "meet_chat": [], "meet_error": None}.items():
    if key not in st.session_state:
        st.session_state[key] = default

LANGUAGES = {
    "english":  "English · Whisper (local)",
    "hinglish": "Hinglish · Gemini Transcribe",
    "bangla":   "Bangla · Gemini Transcribe",
}


def section_head(num: str, title: str):
    st.markdown(
        f'<div class="section-head"><span class="section-num">{num}</span>'
        f'<span class="section-title">{title}</span><span class="section-rule"></span></div>',
        unsafe_allow_html=True,
    )


def card_label(num: str, text: str, hot: bool = False) -> str:
    cls = "num hot" if hot else "num"
    return f'<div class="card-label"><span class="{cls}">{num}</span>{text}</div>'


def analyse(wav_path: str, language: str, speakers: str) -> dict:
    with st.spinner("Preparing audio..."):
        chunks = process_input(wav_path)

    with st.spinner("Transcribing..."):
        original_transcript, transcript = transcribe_all(chunks, language)

    text = speakers if speakers and language == "english" else transcript

    with st.spinner("Writing title and summary..."):
        title = generate_title(text)
        summary = summarize(text)

    with st.spinner("Extracting action items, decisions and questions..."):
        action_items = extract_action_items(text)
        decisions = extract_key_decisions(text)
        questions = extract_questions(text)

    with st.spinner("Building the chat index..."):
        load_vector_store().delete_collection()
        rag_chain = build_rag_chain(text)

    return {
        "title": title.strip().strip('"*# '),
        "original_transcript": original_transcript,
        "transcript": transcript,
        "speakers": speakers,
        "summary": summary,
        "action_items": action_items,
        "key_decisions": decisions,
        "open_questions": questions,
        "rag_chain": rag_chain,
        "language": language,
    }


@st.fragment(run_every=2)
def live_panel():
    seconds = recorder.elapsed()
    recording = f'<span class="rec">● REC {seconds // 60:02d}:{seconds % 60:02d}</span>' if recorder.state["running"] else "Idle"

    with st.container(key="card-live"):
        st.markdown(
            card_label("●", "Live", hot=True)
            + f'<div class="live-row"><span class="live-key">Bot</span><span>{html.escape(joiner.bot["status"])}</span></div>'
            + f'<div class="live-row"><span class="live-key">Recording</span><span>{recording}</span></div>',
            unsafe_allow_html=True,
        )

        captions = joiner.bot["captions"][-8:]
        if captions:
            lines = "".join(
                f'<div class="caption-line"><strong>{html.escape(line["name"])}</strong> {html.escape(line["text"])}</div>'
                for line in captions
            )
            st.markdown(lines, unsafe_allow_html=True)
        else:
            st.markdown('<div class="empty-note">Live captions with speaker names show here while the bot is in the meeting.</div>', unsafe_allow_html=True)


with st.sidebar:
    st.markdown(
        '<div class="side-brand">Video<span>Mind</span></div>'
        '<div class="side-sub">Meetings · control panel</div>',
        unsafe_allow_html=True,
    )

    st.markdown('<div class="side-label">Meeting bot</div>', unsafe_allow_html=True)
    meet_url = st.text_input("Google Meet link", placeholder="https://meet.google.com/abc-defg-hij")
    b1, b2 = st.columns(2)
    join_btn = b1.button("Join", type="primary", width="stretch", disabled=joiner.bot["running"])
    leave_btn = b2.button("Leave", width="stretch", disabled=not joiner.bot["running"])
    sign_in_btn = st.button("Sign in bot account", width="stretch")

    st.markdown('<div class="side-label">Recording</div>', unsafe_allow_html=True)
    language = st.selectbox("Language", list(LANGUAGES), index=0, format_func=lambda key: LANGUAGES[key])
    use_mic = st.checkbox("Include my microphone", value=True)
    r1, r2 = st.columns(2)
    start_btn = r1.button("Start", type="primary", width="stretch", disabled=recorder.state["running"])
    stop_btn = r2.button("Stop", width="stretch", disabled=not recorder.state["running"])

    st.markdown(
        '<div class="side-note">Start and stop recording at any point in the meeting. '
        'Each time you stop, that portion is transcribed and analysed. '
        'Speaker names come from Google Meet captions while the bot is in the call.</div>',
        unsafe_allow_html=True,
    )

if join_btn:
    if meet_url.strip():
        joiner.join_bot(meet_url.strip())
        st.rerun()
    else:
        st.session_state.meet_error = "Paste a Google Meet link first."

if leave_btn:
    joiner.leave_bot()
    st.rerun()

if sign_in_btn:
    joiner.open_sign_in()

if start_btn:
    recorder.start_recording(use_mic)
    st.rerun()

if stop_btn:
    started_at = recorder.state["started_at"]
    wav_path = recorder.stop_recording()
    speakers = joiner.speaker_transcript(started_at, time.time())

st.markdown(
    '<div class="kicker">AI meeting assistant</div>'
    '<div class="wordmark">Meet<span>Mind</span></div>'
    '<div class="tagline">Send a bot into your Google Meet, record any part of the call, '
    'then get a summary, action items and a chat that knows who said what.</div>',
    unsafe_allow_html=True,
)

if st.session_state.meet_error:
    st.markdown(f'<div class="banner banner-error">{html.escape(st.session_state.meet_error)}</div>', unsafe_allow_html=True)

live_panel()

if stop_btn:
    try:
        st.session_state.meet_result = analyse(wav_path, language, speakers)
        st.session_state.meet_chat = []
        st.session_state.meet_error = None
    except Exception as e:
        st.session_state.meet_error = str(e)
    st.rerun()

if st.session_state.meet_result:
    r = st.session_state.meet_result

    section_head("01", "Summary")
    with st.container(key="card-summary"):
        st.markdown(card_label("A", "Overview", hot=True), unsafe_allow_html=True)
        st.markdown(f'<div class="session-title">{html.escape(r["title"])}</div>', unsafe_allow_html=True)
        st.markdown(r["summary"])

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

    section_head("03", "Transcript")
    if r["speakers"]:
        with st.expander("Who said what  ·  from Meet captions", expanded=True):
            st.markdown(f'<div class="transcript-box">{html.escape(r["speakers"])}</div>', unsafe_allow_html=True)
    with st.expander("Audio transcript  ·  English", expanded=not r["speakers"]):
        st.markdown(f'<div class="transcript-box">{html.escape(r["transcript"])}</div>', unsafe_allow_html=True)
    if r["original_transcript"] != r["transcript"]:
        with st.expander(f"Audio transcript  ·  {r['language'].capitalize()} original"):
            st.markdown(f'<div class="transcript-box">{html.escape(r["original_transcript"])}</div>', unsafe_allow_html=True)

    section_head("04", "Ask the meeting")
    for msg in st.session_state.meet_chat:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    question = st.chat_input("Ask a question about this meeting…")
    if question:
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            with st.spinner("Searching the transcript…"):
                answer = ask_question(r["rag_chain"], question)
        st.session_state.meet_chat.append({"role": "user", "content": question})
        st.session_state.meet_chat.append({"role": "assistant", "content": answer})
        st.rerun()
