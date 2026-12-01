
import base64
import json
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import streamlit as st
from knowledge.retriever import KnowledgeBase
from core.engine import SaeedLMCore
from learning.journal import record as journal_record

ROOT = Path(__file__).resolve().parent
TOKENIZER_PATH = ROOT / "tokenizer" / "tokenizer_a8_stable.json"
MODEL_PATH = ROOT / "model" / "bigram_model_a8.npz"

AVATAR_CANDIDATES = [
    ROOT / "saeedlm_avatar.png",
    ROOT / "saeedlm_robot.png",
]

TOKEN_PATTERN = re.compile(
    r'\[(?:USER|ASSISTANT|SYSTEM)\]'
    r'|[^\W\d_]+'
    r'|\d+'
    r'|[^\w\s]',
    re.UNICODE,
)

GREETINGS = {
    "السلام عليكم": "وعليكم السلام ورحمة الله وبركاته، أهلاً بك!",
    "سلام عليكم": "وعليكم السلام ورحمة الله وبركاته، أهلاً بك!",
    "مرحبا": "مرحباً بك! كيف أستطيع مساعدتك؟",
    "اهلا": "أهلاً وسهلاً بك!",
    "صباح الخير": "صباح النور والسرور!",
    "مساء الخير": "مساء النور والسرور!",
    "كيف حالك": "أنا SaeedLM، جاهز لمساعدتك!",
    "من انت": "أنا SaeedLM، نموذج لغوي تجريبي قيد التطوير.",
    "من الذي برمجك": "طوّر سعيد المسوري مشروع SaeedLM.",
    "من برمجك": "طوّر سعيد المسوري مشروع SaeedLM.",
    "تعرف سعيد المسوري": "سعيد المسوري هو صاحب مشروع SaeedLM ومطوّره.",
}



def normalize(text):
    text = str(text or "").strip().lower()
    text = text.translate(str.maketrans({
        "أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا",
        "ى": "ي", "ئ": "ي", "ؤ": "و", "ة": "ه",
    }))
    text = re.sub(r"[\u064B-\u065F\u0670\u0640]", "", text)
    text = re.sub(r"[^\w\s\u0600-\u06FF]", " ", text)
    return " ".join(text.split())


st.set_page_config(
    page_title="SaeedLM",
    page_icon="🧠",
    layout="wide",
)

avatar_path = next(
    (p for p in AVATAR_CANDIDATES if p.is_file()),
    None
)
avatar_data_uri = (
    "data:image/png;base64,"
    + base64.b64encode(avatar_path.read_bytes()).decode("ascii")
    if avatar_path else ""
)

voice_slot = st.empty()


st.markdown(
    """
    <div style="text-align:center;padding:18px;
                background:#07111f;border:1px solid #D4AF37;
                border-radius:14px;">
      <h1 style="color:#D4AF37;">🧠 SaeedLM</h1>
      <p style="color:#00e5ff;">نموذج لغوي عربي تجريبي مستقل</p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.caption(
    "نسخة تجريبية مبنية على نموذج Bigram؛ "
    "قد تكون بعض الإجابات قصيرة أو غير مترابطة."
)


@st.cache_resource
def load_model():
    with TOKENIZER_PATH.open(encoding="utf-8") as f:
        vocab = json.load(f)

    with np.load(MODEL_PATH) as data:
        transition = data["transition"].astype(np.float64)

    required = ["[UNK]", "[BOS]", "[EOS]", "[USER]", "[ASSISTANT]"]
    if not all(token in vocab for token in required):
        raise ValueError("بعض الرموز الأساسية غير موجودة في tokenizer.")

    if transition.shape != (len(vocab), len(vocab)):
        raise ValueError("أبعاد النموذج لا تطابق tokenizer.")

    if not np.isfinite(transition).all():
        raise ValueError("توجد قيم غير صالحة في مصفوفة النموذج.")

    id_to_token = {int(idx): token for token, idx in vocab.items()}
    return vocab, id_to_token, transition



def load_lessons():
    path = ROOT / "learning" / "lessons_v4.jsonl"
    lessons = []
    if not path.is_file():
        return lessons
    with path.open(encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue
            try:
                item = json.loads(line)
                if isinstance(item, dict):
                    lessons.append(item)
            except json.JSONDecodeError:
                continue
    return lessons


def search_lessons(question, lessons, limit=2):
    query = set(normalize(question).split())
    ignored = {"من", "ما", "هو", "هي", "في", "على", "عن", "هل"}
    query -= ignored
    if not query:
        return []

    results = []
    for lesson in lessons:
        fields = " ".join(str(lesson.get(k, "")) for k in (
            "title", "objective", "content", "exercise", "assessment"
        ))
        words = set(normalize(fields).split())
        score = len(query & words)
        if score >= 2:
            results.append((score, lesson))

    results.sort(key=lambda item: item[0], reverse=True)
    return results[:limit]


def safe_journal(kind, title, details):
    try:
        journal_record(kind, title, details)
    except Exception:
        pass


LAST_SOURCE = "A8"


def generate_reply(question, vocab, id_to_token, transition):
    global LAST_SOURCE

    result = core_engine.respond(question)
    LAST_SOURCE = result.source
    return result.text


try:
    vocab, id_to_token, transition = load_model()
    kb = KnowledgeBase()
    lessons = load_lessons()

    core_engine = SaeedLMCore(
        knowledge_base=kb,
        lessons=lessons,
        vocab=vocab,
        id_to_token=id_to_token,
        transition=transition,
    )
except Exception as exc:
    st.error(f"تعذر تحميل النموذج: {exc}")
    st.stop()

if "messages" not in st.session_state:
    st.session_state.messages = []

if st.button("مسح المحادثة"):
    st.session_state.messages = []
    st.rerun()

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

question = st.chat_input("اكتب رسالتك إلى SaeedLM...")

if question:
    st.session_state.messages.append(
        {"role": "user", "content": question}
    )
    with st.chat_message("user"):
        st.markdown(question)

    answer = generate_reply(
        question, vocab, id_to_token, transition
    )

    st.session_state.messages.append(
        {"role": "assistant", "content": answer}
    )
    safe_journal("interaction", "محادثة SaeedLM", f"المصدر: {LAST_SOURCE} | السؤال: {question[:300]}")
    with st.chat_message("assistant"):
        st.markdown(answer)


# ===== SAeedLM GOOGLE SYSTEM VOICE + GLOW =====

latest_answer = next(
    (
        m["content"]
        for m in reversed(st.session_state.messages)
        if m["role"] == "assistant"
    ),
    ""
)

@st.fragment(run_every="500ms")
def saeed_voice_panel():

    process = st.session_state.get("saeed_tts_process")

    if process is not None and process.poll() is not None:
        st.session_state.saeed_tts_process = None
        process = None

    speaking = process is not None

    st.markdown("""
    <style>
    .saeed-voice-panel {
        text-align:center;
        padding:18px;
        border:1px solid #D4AF37;
        border-radius:18px;
        background:linear-gradient(145deg,#07111f,#10243b);
    }

    .saeed-avatar {
        width:180px;
        height:180px;
        object-fit:cover;
        border-radius:50%;
        border:3px solid #00E5FF;
        box-shadow:0 0 14px #00E5FF;
        transition:all .3s ease;
    }

    .saeed-speaking .saeed-avatar {
        animation:saeedGlow 1.2s infinite alternate;
    }

    @keyframes saeedGlow {
        0% {
            box-shadow:0 0 12px #00E5FF,
                       0 0 25px #00E5FF;
            border-color:#00E5FF;
            transform:scale(1);
        }
        100% {
            box-shadow:0 0 30px #00E5FF,
                       0 0 55px #D4AF37,
                       0 0 75px #D4AF37;
            border-color:#D4AF37;
            transform:scale(1.045);
        }
    }

    .saeed-title {
        color:#D4AF37;
        font-size:22px;
        font-weight:bold;
        margin:12px;
    }
    </style>
    """, unsafe_allow_html=True)

    image_html = ""
    if avatar_data_uri:
        image_html = (
            '<img class="saeed-avatar" src="'
            + avatar_data_uri
            + '" alt="SaeedLM">'
        )

    panel_class = "saeed-voice-panel"
    if speaking:
        panel_class += " saeed-speaking"

    st.markdown(
        f'<div class="{panel_class}">'
        f'{image_html}'
        '<div class="saeed-title">🤖 SaeedLM</div>'
        '</div>',
        unsafe_allow_html=True
    )

    if speaking:
        st.success("🟢 سعيد يتحدث الآن... الإضاءة نشطة")
    else:
        st.caption("🔊 محرك Google العربي | ar-SA | سرعة 0.90")

    if latest_answer and not speaking:
        if st.button(
            "🔊 استمع إلى إجابة SaeedLM",
            key="saeed_google_speak"
        ):
            try:
                st.session_state.saeed_tts_process = subprocess.Popen(
                    [
                        "termux-tts-speak",
                        "-e", "com.google.android.tts",
                        "-l", "ar",
                        "-n", "SA",
                        "-r", "0.90",
                        latest_answer
                    ],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL
                )
            except Exception as error:
                st.error(f"تعذر تشغيل الصوت: {error}")

    elif not latest_answer:
        st.info("اكتب رسالة أولاً للحصول على إجابة صوتية.")

saeed_voice_panel()

# ===== END VOICE + LIGHT =====

st.caption("SaeedLM | الإصدار V4")
