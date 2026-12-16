import whisper
import os
from pydub import AudioSegment
from google import genai
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser


WHISPER_MODEL = os.getenv("WHISPER_MODEL", "small")


GEMINI_TRANSCRIBE_MODEL = "gemini-transcribe-1"
GEMINI_TRANSLATE_MODEL = "gemini-3.1-flash-lite"

_model = None


def load_model():

    global _model

    if _model is None:
        print(f"Loading Whisper model: {WHISPER_MODEL} ...")
        _model = whisper.load_model(WHISPER_MODEL)
        print("Whisper model loaded.")
    return _model


def transcribe_chunk_whisper(chunk_path: str) -> str:

    model = load_model()

    result = model.transcribe(chunk_path, task="transcribe")
    return result["text"]


def _send_to_gemini(audio_path: str) -> str:
    client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"), http_options={"api_version": "v1beta"})

    audio_file = client.files.upload(file=audio_path)

    try:
        response = client.interactions.create(
            model=GEMINI_TRANSCRIBE_MODEL,
            input=[{"type": "audio", "uri": audio_file.uri, "mime_type": audio_file.mime_type}],
        )
    finally:
        client.files.delete(name=audio_file.name)

    return response.output_text


def transcribe_chunk_gemini(chunk_path: str) -> str:
    if not os.getenv("GEMINI_API_KEY"):
        raise RuntimeError("GEMINI_API_KEY is not set in environment / .env")

    audio = AudioSegment.from_wav(chunk_path)
    audio = audio.set_channels(1).set_frame_rate(16000)

    small_path = os.path.join(os.path.dirname(chunk_path), "gemini_upload_16k.wav")
    audio.export(small_path, format="wav")

    try:
        print("  → Sending to Gemini Transcribe ...")
        return _send_to_gemini(small_path).strip()
    finally:
        if os.path.exists(small_path):
            os.remove(small_path)


def translate_to_english(text: str) -> str:
    llm = ChatGoogleGenerativeAI(
        model=GEMINI_TRANSLATE_MODEL,
        google_api_key=os.getenv("GEMINI_API_KEY"),
        temperature=0,
    )

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "Translate this transcript into English. Keep the meaning and every detail. "
            "If parts are already in English, keep them as they are. "
            "Return only the English translation, nothing else.",
        ),
        ("human", "{text}"),
    ])

    chain = prompt | llm | StrOutputParser()

    return chain.invoke({"text": text})


def transcribe_chunk(chunk_path: str, language: str = "english") -> str:
    """
    Route one chunk to Whisper or Gemini depending on language choice.
    - english  → Whisper (local model)
    - hinglish → Gemini Transcribe (keeps the original language)
    - bangla   → Gemini Transcribe (keeps the original language)
    """
    if language.lower() in ["hinglish", "bangla"]:
        return transcribe_chunk_gemini(chunk_path)
    return transcribe_chunk_whisper(chunk_path)


def transcribe_all(chunks: list, language: str = "english") -> tuple:
    original_transcript = ""
    english_transcript = ""

    needs_translation = language.lower() in ["hinglish", "bangla"]

    engine = "Gemini Transcribe" if needs_translation else "Whisper"
    print(f"Using {engine} for transcription.")

    for i, chunk in enumerate(chunks):

        print(f"Transcribing chunk {i + 1}/{len(chunks)}...")

        text = transcribe_chunk(chunk, language=language)

        original_transcript += text + " "

        if needs_translation:
            print(f"Translating chunk {i + 1}/{len(chunks)} to English...")
            text = translate_to_english(text)

        english_transcript += text + " "

    print("Transcription complete.")

    return original_transcript.strip(), english_transcript.strip()
