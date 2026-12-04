
import base64
import json
import re
import shutil
from pathlib import Path

import numpy as np
import streamlit as st
import streamlit.components.v1 as components
from knowledge.retriever import KnowledgeBase
from core.engine import SaeedLMCore
from learning.journal import record as journal_record

ROOT = Path(__file__).resolve().parent
TOKENIZER_PATH = ROOT / "tokenizer" / "tokenizer_a8_stable.json"
MODEL_PATH = ROOT / "model" / "bigram_model_a8.npz"

AVATAR_CANDIDATES = [
    ROOT / "saeedlm_avatar.png",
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



# ===== SAeedLM SPEECH-TO-TEXT HELPER =====
WHISPER_CPP_BIN = Path.home() / "Saeed-market-ads" / "whisper.cpp" / "build" / "bin" / "whisper-cli"
WHISPER_CPP_MODELS = [
    Path.home() / "Saeed-market-ads" / "whisper.cpp" / "models" / "ggml-base.bin",
    Path.home() / "Saeed-market-ads" / "whisper.cpp" / "models" / "ggml-tiny.bin",
]

def _pick_whisper_model() -> Path | None:
    for candidate in WHISPER_CPP_MODELS:
        if candidate.exists():
            return candidate
    return None

def transcribe_audio_bytes(audio_bytes: bytes) -> tuple[str, str]:
    if not audio_bytes:
        return "", "لم يتم التقاط أي صوت."

    import subprocess
    import tempfile

    model_path = _pick_whisper_model()
    if not WHISPER_CPP_BIN.exists() or model_path is None:
        return "", "مسار whisper-cli أو نموذج ggml غير متوفر محلياً."

    try:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as tmp_wav:
            tmp_wav.write(audio_bytes)
            tmp_wav.flush()
            cmd = [
                str(WHISPER_CPP_BIN),
                "-m", str(model_path),
                "-l", "ar",
                "-nt",
                "-np",
                "-f", tmp_wav.name,
            ]
            proc = subprocess.run(
                cmd, capture_output=True, text=True, timeout=90
            )
            if proc.returncode != 0:
                err_msg = (proc.stderr or proc.stdout or "").strip()[:200]
                return "", f"تعذر تفريغ الصوت ({proc.returncode}): {err_msg}"

            recognized = " ".join(
                line.strip()
                for line in proc.stdout.splitlines()
                if line.strip()
            )
            if not recognized:
                return "", "لم يتم التعرف على كلام واضح في التسجيل."
            return recognized, f"whisper.cpp ({model_path.name})"

    except subprocess.TimeoutExpired:
        return "", "انتهت مهلة تحويل الصوت؛ جرّب تسجيلاً أقصر."
    except Exception as exc:
        return "", f"خطأ أثناء تحويل الصوت: {exc}"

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


# ===== SAEEDLM COLORS THEME =====
st.markdown("""
<style>
.stApp {
    background: #07111F;
    color: #F4F7FC;
}

h1, h2, h3 {
    color: #D4AF37 !important;
}

.stTabs [data-baseweb="tab"] {
    color: #B8C5D9;
    font-weight: 700;
}

.stTabs [aria-selected="true"] {
    color: #D4AF37 !important;
    border-bottom: 3px solid #D4AF37 !important;
}

.stButton > button,
.stFormSubmitButton > button {
    background: linear-gradient(135deg, #D4AF37, #A98220);
    color: #07111F;
    border: 1px solid #E7C65C;
    border-radius: 10px;
    font-weight: bold;
}

.stButton > button:hover {
    border-color: #00D9E8;
    color: #00D9E8;
}

[data-testid="stMetric"] {
    background: #142236;
    border: 1px solid #34445B;
    padding: 14px;
    border-radius: 12px;
}

[data-testid="stExpander"] {
    background: #101D30;
    border: 1px solid #34445B;
    border-radius: 12px;
}

hr {
    border-color: #D4AF37;
}
</style>
""", unsafe_allow_html=True)
# ===== END SAEEDLM COLORS THEME =====


avatar_path = next(
    (p for p in AVATAR_CANDIDATES if p.is_file()),
    None
)
avatar_data_uri = (
    "data:image/png;base64,"
    + base64.b64encode(avatar_path.read_bytes()).decode("ascii")
    if avatar_path else ""
)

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

voice_slot = st.empty()
audio_value = st.audio_input(
    "🎙️ تحدث إلى SaeedLM",
    sample_rate=16000,
    key="saeedlm_audio_input"
)
voice_question = ""

if audio_value is not None:
    audio_bytes = audio_value.getvalue()
    audio_sig = (
        len(audio_bytes),
        hash(audio_bytes[:256]) if audio_bytes else 0
    )

    if st.session_state.get("last_audio_sig") != audio_sig:
        st.session_state["last_audio_sig"] = audio_sig

        with st.spinner("🎧 جاري تحويل الصوت إلى نص..."):
            spoken_text, stt_status = transcribe_audio_bytes(audio_bytes)

        if spoken_text:
            voice_question = spoken_text
            st.success(f"تم سماعك ({stt_status}): {spoken_text}")
        else:
            st.info(stt_status)


typed_question = st.chat_input("اكتب رسالتك إلى SaeedLM...")
question = typed_question or voice_question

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


# ===== SAeedLM VOICE + INTERACTIVE LIGHT =====
latest_answer = next(
    (
        m["content"]
        for m in reversed(st.session_state.messages)
        if m["role"] == "assistant"
    ),
    ""
)

def render_saeed_voice_component(answer_text: str, avatar_uri: str):
    # حماية النص من إغلاق وسم </script> داخل HTML
    escaped_answer = re.sub(r"</script", "<\\/script", answer_text or "", flags=re.IGNORECASE)
    safe_answer = json.dumps(escaped_answer, ensure_ascii=False)
    safe_avatar = json.dumps(avatar_uri or "", ensure_ascii=False)
    disabled_attr = "" if (answer_text and answer_text.strip()) else "disabled"

    html = f"""
    <html>
    <head>
      <style>
        body {{
          margin: 0;
          padding: 0;
          background: transparent;
          font-family: sans-serif;
          color: #ffffff;
        }}
        .panel {{
          text-align: center;
          padding: 18px;
          border: 1px solid #D4AF37;
          border-radius: 18px;
          background: linear-gradient(145deg, #07111f, #10243b);
        }}
        .avatar {{
          width: 170px;
          height: 170px;
          object-fit: cover;
          border-radius: 50%;
          border: 3px solid #00E5FF;
          box-shadow: 0 0 14px #00E5FF;
          transition: all 0.3s ease;
        }}
        .panel.speaking .avatar {{
          animation: saeedGlow 1.2s infinite alternate;
        }}
        @keyframes saeedGlow {{
          0% {{
            box-shadow: 0 0 12px #00E5FF, 0 0 25px #00E5FF;
            border-color: #00E5FF;
            transform: scale(1);
          }}
          100% {{
            box-shadow: 0 0 28px #00E5FF, 0 0 55px #D4AF37, 0 0 75px #D4AF37;
            border-color: #D4AF37;
            transform: scale(1.045);
          }}
        }}
        h3 {{
          color: #D4AF37;
          margin: 12px 0 6px;
          font-size: 22px;
        }}
        #status {{
          margin: 6px 0 14px;
          color: #00e5ff;
          font-size: 15px;
        }}
        button {{
          border: 1px solid #00E5FF;
          border-radius: 12px;
          padding: 10px 16px;
          margin: 4px;
          color: #ffffff;
          background: #102c49;
          font-size: 14px;
          cursor: pointer;
        }}
        button:disabled {{
          opacity: 0.45;
          cursor: not-allowed;
        }}
      </style>
    </head>
    <body>
      <div class="panel" id="panel">
        <img class="avatar" id="avatarImg" alt="SaeedLM">
        <h3>🤖 SaeedLM</h3>
        <p id="status">{"جاهز للتحدث معك" if not disabled_attr else "اكتب رسالة أولاً للحصول على إجابة صوتية."}</p>
        <button id="speak" {disabled_attr}>🔊 استمع إلى الإجابة</button>
        <button id="stop">⏹ إيقاف الصوت</button>
      </div>

      <script>
        const answer = {safe_answer};
        const avatarUri = {safe_avatar};
        const avatarImg = document.getElementById("avatarImg");
        if (avatarUri) {{
          avatarImg.src = avatarUri;
        }} else {{
          avatarImg.style.display = "none";
        }}

        const panel = document.getElementById("panel");
        const status = document.getElementById("status");
        const speak = document.getElementById("speak");
        const stop = document.getElementById("stop");

        let selectedArabicVoice = null;

        function refreshVoices() {{
          if (!("speechSynthesis" in window)) return;
          const voices = window.speechSynthesis.getVoices() || [];
          selectedArabicVoice =
            voices.find(v => v.lang && v.lang.toLowerCase() === "ar-sa") ||
            voices.find(v => v.lang && v.lang.toLowerCase().startsWith("ar")) ||
            null;
        }}

        if ("speechSynthesis" in window) {{
          refreshVoices();
          window.speechSynthesis.addEventListener("voiceschanged", refreshVoices);
        }}

        function startSpeech() {{
          if (!answer || !("speechSynthesis" in window)) {{
            panel.classList.remove("speaking");
            status.textContent = "الصوت غير متاح في المتصفح";
            return;
          }}

          refreshVoices();
          window.speechSynthesis.cancel();

          const utterance = new SpeechSynthesisUtterance(answer);
          utterance.lang = "ar-SA";
          utterance.rate = 0.93;
          utterance.pitch = 1.02;

          if (selectedArabicVoice) {{
            utterance.voice = selectedArabicVoice;
            utterance.lang = selectedArabicVoice.lang || "ar-SA";
          }}

          utterance.onstart = function() {{
            panel.classList.add("speaking");
            status.textContent = "🟢 سعيد يتحدث الآن...";
          }};
          utterance.onend = function() {{
            panel.classList.remove("speaking");
            status.textContent = "اكتمل الحديث";
          }};
          utterance.onerror = function() {{
            panel.classList.remove("speaking");
            status.textContent = "تعذر تشغيل الصوت";
          }};

          window.speechSynthesis.speak(utterance);
        }}

        if (speak) {{
          speak.onclick = startSpeech;
        }}

        stop.onclick = function() {{
          if ("speechSynthesis" in window) {{
            window.speechSynthesis.cancel();
          }}
          panel.classList.remove("speaking");
          status.textContent = "تم إيقاف الصوت";
        }};
      </script>
    </body>
    </html>
    """

    components.html(html, height=340)

with voice_slot.container():
    render_saeed_voice_component(latest_answer, avatar_data_uri)

# ===== END VOICE + LIGHT =====

st.caption("SaeedLM | الإصدار V4")
