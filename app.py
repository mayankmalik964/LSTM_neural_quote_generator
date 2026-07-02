"""
ORACLE // LSTM Quote Synthesizer
---------------------------------
Streamlit front-end for the LSTM next-word quote generator.

Expected artifacts in the same directory as this script:
    lstm_model.h5    - trained Keras Sequential model
    tokenizer.pkl     - pickled Keras Tokenizer
    max_len.pkl       - pickled int, the pre-padding length used at training time (745)

Run with:
    streamlit run app.py
"""

import re
import time
import pickle
import string

import numpy as np
import streamlit as st
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

# --------------------------------------------------------------------------
# PAGE CONFIG
# --------------------------------------------------------------------------
st.set_page_config(
    page_title="ORACLE // Quote Synthesizer",
    page_icon="🔮",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --------------------------------------------------------------------------
# CONSTANTS (mirrors the training pipeline)
# --------------------------------------------------------------------------
VOCAB_SIZE = 9000
EMBED_DIM = 50
LSTM_UNITS = 128
MODEL_PATH = "lstm_model.h5"
TOKENIZER_PATH = "tokenizer.pkl"
MAX_LEN_PATH = "max_len.pkl"

# --------------------------------------------------------------------------
# CYBERPUNK THEME — CSS
# --------------------------------------------------------------------------
CYBERPUNK_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@500;700;900&family=Share+Tech+Mono&display=swap');

:root{
    --bg-void:      #060a10;
    --bg-panel:     #0c131c;
    --bg-panel-2:   #0f1826;
    --cyan:         #00fff2;
    --magenta:      #ff2bd6;
    --amber:        #ffb000;
    --text-main:    #d7f4ff;
    --text-dim:     #5c7a8a;
    --border-dim:   rgba(0,255,242,0.18);
}

html, body, [class*="css"]  { font-family: 'Share Tech Mono', monospace; }

/* ---------- animated grid backdrop ---------- */
.stApp{
    background:
        radial-gradient(circle at 15% 10%, rgba(255,43,214,0.10), transparent 40%),
        radial-gradient(circle at 85% 90%, rgba(0,255,242,0.10), transparent 40%),
        repeating-linear-gradient(0deg, rgba(0,255,242,0.045) 0px, rgba(0,255,242,0.045) 1px, transparent 1px, transparent 40px),
        repeating-linear-gradient(90deg, rgba(0,255,242,0.045) 0px, rgba(0,255,242,0.045) 1px, transparent 1px, transparent 40px),
        var(--bg-void);
    background-size: auto, auto, 40px 40px, 40px 40px, auto;
    animation: gridDrift 28s linear infinite;
}
@keyframes gridDrift{
    0%   { background-position: 0 0, 0 0, 0 0, 0 0, 0 0; }
    100% { background-position: 0 0, 0 0, 40px 40px, -40px 40px, 0 0; }
}

/* ---------- scrollbar ---------- */
::-webkit-scrollbar{ width: 10px; }
::-webkit-scrollbar-track{ background: var(--bg-void); }
::-webkit-scrollbar-thumb{ background: var(--cyan); border-radius: 4px; }

/* ---------- hero / glitch title ---------- */
.oracle-hero{ text-align:center; padding: 1.6rem 0 0.4rem 0; }
.oracle-eyebrow{
    font-size: 0.75rem; letter-spacing: 0.45em; color: var(--magenta);
    text-transform: uppercase; margin-bottom: 0.6rem;
}
.oracle-title{
    font-family: 'Orbitron', sans-serif; font-weight: 900;
    font-size: clamp(2.1rem, 5vw, 3.4rem);
    color: var(--text-main);
    letter-spacing: 0.08em;
    position: relative;
    text-shadow: 0 0 6px rgba(0,255,242,0.55), 0 0 22px rgba(0,255,242,0.25);
    animation: flicker 6s infinite;
}
.oracle-title span{ color: var(--cyan); }
@keyframes flicker{
    0%, 92%, 100% { opacity: 1; }
    93% { opacity: 0.55; }
    94% { opacity: 1; }
    95% { opacity: 0.35; }
    96% { opacity: 1; }
}
.oracle-subtitle{
    color: var(--text-dim); font-size: 0.9rem; letter-spacing: 0.08em;
    margin-top: 0.4rem;
}

/* ---------- status chips ---------- */
.chip-row{ display:flex; gap:0.6rem; justify-content:center; flex-wrap:wrap; margin: 1.1rem 0 1.8rem 0; }
.chip{
    border: 1px solid var(--border-dim); background: rgba(0,255,242,0.04);
    color: var(--text-dim); font-size: 0.72rem; letter-spacing: 0.05em;
    padding: 0.3rem 0.7rem; border-radius: 999px;
}
.chip b{ color: var(--cyan); }

/* ---------- terminal panel ---------- */
.term-panel{
    background: linear-gradient(180deg, var(--bg-panel) 0%, var(--bg-panel-2) 100%);
    border: 1px solid var(--border-dim);
    border-radius: 6px;
    padding: 1.3rem 1.4rem 1.5rem 1.4rem;
    box-shadow: 0 0 0 1px rgba(0,255,242,0.04), 0 0 30px rgba(0,255,242,0.06);
    position: relative;
    margin-bottom: 1.4rem;
}
.term-panel::before{
    content: "";
    position: absolute; inset: 0; border-radius: 6px; pointer-events:none;
    background: repeating-linear-gradient(0deg, rgba(255,255,255,0.015) 0px, rgba(255,255,255,0.015) 1px, transparent 1px, transparent 3px);
}
.term-header{
    display:flex; align-items:center; gap:0.5rem;
    font-size: 0.72rem; letter-spacing: 0.12em; color: var(--text-dim);
    text-transform: uppercase; margin-bottom: 0.9rem;
}
.term-dot{ width:8px; height:8px; border-radius:50%; background: var(--cyan); box-shadow: 0 0 8px var(--cyan); }
.term-dot.mag{ background: var(--magenta); box-shadow: 0 0 8px var(--magenta); }

/* ---------- streamlit widget overrides ---------- */
div[data-testid="stTextArea"] textarea{
    background: #050a0f !important;
    color: var(--cyan) !important;
    border: 1px solid var(--border-dim) !important;
    border-radius: 4px !important;
    font-family: 'Share Tech Mono', monospace !important;
    font-size: 0.95rem !important;
    caret-color: var(--amber);
}
div[data-testid="stTextArea"] textarea:focus{
    box-shadow: 0 0 0 1px var(--cyan), 0 0 14px rgba(0,255,242,0.35) !important;
}
label[data-testid="stWidgetLabel"] p{
    color: var(--text-dim) !important; font-size: 0.75rem !important;
    letter-spacing: 0.08em; text-transform: uppercase;
}

div[data-testid="stSlider"] div[role="slider"]{
    background-color: var(--amber) !important;
    box-shadow: 0 0 10px var(--amber) !important;
    border: none !important;
}
div[data-testid="stSlider"] div[data-baseweb="slider"] > div > div{
    background: linear-gradient(90deg, var(--magenta), var(--cyan)) !important;
}

.stButton > button{
    width: 100%;
    background: transparent !important;
    color: var(--cyan) !important;
    border: 1px solid var(--cyan) !important;
    border-radius: 4px !important;
    font-family: 'Orbitron', sans-serif !important;
    letter-spacing: 0.15em;
    font-weight: 700;
    padding: 0.6rem 0 !important;
    text-transform: uppercase;
    transition: all 0.15s ease;
}
.stButton > button:hover{
    background: var(--cyan) !important;
    color: #051014 !important;
    box-shadow: 0 0 22px rgba(0,255,242,0.55);
}
.stButton > button:active{
    background: var(--magenta) !important;
    border-color: var(--magenta) !important;
    box-shadow: 0 0 22px rgba(255,43,214,0.55);
}

/* ---------- output quote card ---------- */
.quote-card{
    background: #050a0f;
    border: 1px solid rgba(0,255,242,0.35);
    border-left: 3px solid var(--magenta);
    border-radius: 4px;
    padding: 1.4rem 1.6rem;
    min-height: 120px;
    font-size: 1.15rem;
    line-height: 1.65;
    color: var(--text-main);
}
.quote-cursor{
    display:inline-block; width: 9px; height: 1.1em; background: var(--amber);
    box-shadow: 0 0 8px var(--amber); vertical-align: text-bottom;
    animation: blink 0.9s steps(1) infinite;
}
@keyframes blink{ 50% { opacity: 0; } }

/* ---------- pulse bars (decorative "neural activity") ---------- */
.pulse-row{ display:flex; gap:4px; align-items:flex-end; height: 22px; margin-top: 0.9rem; }
.pulse-bar{
    width: 4px; background: var(--cyan); box-shadow: 0 0 6px var(--cyan);
    animation: pulseUp 1.1s ease-in-out infinite;
    border-radius: 2px;
}
.pulse-bar:nth-child(2n){ background: var(--magenta); box-shadow: 0 0 6px var(--magenta); animation-delay: 0.15s; }
.pulse-bar:nth-child(3n){ animation-delay: 0.3s; }
.pulse-bar:nth-child(4n){ animation-delay: 0.45s; }
.pulse-bar:nth-child(5n){ animation-delay: 0.6s; }
@keyframes pulseUp{
    0%, 100% { height: 4px; opacity: 0.5; }
    50% { height: 22px; opacity: 1; }
}

/* ---------- sidebar ---------- */
section[data-testid="stSidebar"]{
    background: linear-gradient(180deg, #060a10 0%, #0a0f16 100%);
    border-right: 1px solid var(--border-dim);
}
.sidebar-title{
    font-family: 'Orbitron', sans-serif; color: var(--cyan);
    letter-spacing: 0.12em; font-size: 0.85rem; text-transform: uppercase;
    margin-bottom: 0.8rem;
}
.diag-row{
    display:flex; justify-content:space-between; font-size: 0.78rem;
    color: var(--text-dim); padding: 0.35rem 0; border-bottom: 1px dashed rgba(0,255,242,0.12);
}
.diag-row b{ color: var(--text-main); }

footer, #MainMenu { visibility: hidden; }
</style>
"""

st.markdown(CYBERPUNK_CSS, unsafe_allow_html=True)

# --------------------------------------------------------------------------
# ARTIFACT LOADERS
# --------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def get_model():
    return load_model(MODEL_PATH)


@st.cache_data(show_spinner=False)
def get_tokenizer():
    with open(TOKENIZER_PATH, "rb") as f:
        return pickle.load(f)


@st.cache_data(show_spinner=False)
def get_max_len():
    with open(MAX_LEN_PATH, "rb") as f:
        return pickle.load(f)


def clean_seed_text(text: str) -> str:
    """Mirrors the training-time cleaning: lowercase, strip punctuation and smart quotes."""
    text = text.lower()
    text = re.sub(r"[\u2018\u2019\u201c\u201d\"]", "", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    return text.strip()


def generate_text(seed_text, next_words, model, tokenizer, max_len, placeholder=None):
    """
    Greedy next-word generation loop.

    NOTE: max_len.pkl (745) is the pre-padding length used on the *full*
    n-gram sequences (input + target word) at training time. The model was
    therefore trained on inputs of length (max_len - 1), so that is the
    length we pad each prediction step to. If your pipeline instead saved
    the input length directly in max_len.pkl, change `max_len - 1` below to
    `max_len`.
    """
    input_len = max_len - 1
    generated = seed_text

    for _ in range(next_words):
        token_list = tokenizer.texts_to_sequences([generated])[0]
        token_list = pad_sequences([token_list], maxlen=input_len, padding="pre")

        predicted_probs = model.predict(token_list, verbose=0)
        predicted_index = int(np.argmax(predicted_probs, axis=1)[0])

        output_word = tokenizer.index_word.get(predicted_index, "")
        if not output_word or output_word == "<OOV>":
            break

        generated += " " + output_word

        if placeholder is not None:
            placeholder.markdown(
                f'<div class="quote-card">{generated}<span class="quote-cursor"></span></div>',
                unsafe_allow_html=True,
            )
            time.sleep(0.05)

    return generated


# --------------------------------------------------------------------------
# SIDEBAR — SYSTEM DIAGNOSTICS
# --------------------------------------------------------------------------
with st.sidebar:
    st.markdown('<div class="sidebar-title">// System Diagnostics</div>', unsafe_allow_html=True)
    st.markdown(
        f"""
        <div class="diag-row"><span>Architecture</span><b>LSTM · Sequential</b></div>
        <div class="diag-row"><span>Vocab size</span><b>{VOCAB_SIZE:,}</b></div>
        <div class="diag-row"><span>Embedding dim</span><b>{EMBED_DIM}</b></div>
        <div class="diag-row"><span>LSTM units</span><b>{LSTM_UNITS}</b></div>
        <div class="diag-row"><span>Loss</span><b>categorical_crossentropy</b></div>
        <div class="diag-row"><span>Optimizer</span><b>Adam</b></div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="sidebar-title">// Artifacts</div>', unsafe_allow_html=True)
    st.markdown(
        f"""
        <div class="diag-row"><span>Model</span><b>{MODEL_PATH}</b></div>
        <div class="diag-row"><span>Tokenizer</span><b>{TOKENIZER_PATH}</b></div>
        <div class="diag-row"><span>Max len</span><b>{MAX_LEN_PATH}</b></div>
        """,
        unsafe_allow_html=True,
    )

# --------------------------------------------------------------------------
# HERO
# --------------------------------------------------------------------------
st.markdown(
    """
    <div class="oracle-hero">
        <div class="oracle-eyebrow">Neural Text Synthesis Terminal</div>
        <div class="oracle-title">O R A C L E<span>.</span>LSTM</div>
        <div class="oracle-subtitle">seed a phrase &mdash; the network predicts what comes next, one word at a time</div>
    </div>
    """,
    unsafe_allow_html=True,
)
st.markdown(
    f"""
    <div class="chip-row">
        <div class="chip">VOCAB <b>{VOCAB_SIZE:,}</b></div>
        <div class="chip">EMBED <b>{EMBED_DIM}d</b></div>
        <div class="chip">LSTM <b>{LSTM_UNITS}u</b></div>
        <div class="chip">MODE <b>SOFTMAX / GREEDY</b></div>
    </div>
    """,
    unsafe_allow_html=True,
)

# --------------------------------------------------------------------------
# LOAD ARTIFACTS
# --------------------------------------------------------------------------
try:
    with st.spinner("Booting neural core..."):
        model = get_model()
        tokenizer = get_tokenizer()
        max_len = get_max_len()
    artifacts_ready = True
except FileNotFoundError as e:
    artifacts_ready = False
    st.error(
        f"⚠ Missing artifact: `{e.filename}`. Place `lstm_model.h5`, `tokenizer.pkl` "
        f"and `max_len.pkl` in the same directory as this script."
    )

# --------------------------------------------------------------------------
# MAIN LAYOUT — INPUT / OUTPUT TERMINALS
# --------------------------------------------------------------------------
col_in, col_out = st.columns([1, 1.3], gap="large")

with col_in:
    st.markdown(
        """
        <div class="term-panel">
            <div class="term-header"><span class="term-dot"></span> INPUT_STREAM.seed</div>
        """,
        unsafe_allow_html=True,
    )

    seed_text = st.text_area(
        "Seed text",
        placeholder="e.g. the only way to do great work is",
        height=110,
        label_visibility="visible",
    )

    num_words = st.slider(
        "Number of words to generate",
        min_value=1,
        max_value=50,
        value=15,
        step=1,
    )

    generate_clicked = st.button("▶ Generate")

    st.markdown("</div>", unsafe_allow_html=True)

with col_out:
    st.markdown(
        """
        <div class="term-panel">
            <div class="term-header"><span class="term-dot mag"></span> OUTPUT_STREAM.quote</div>
        """,
        unsafe_allow_html=True,
    )

    output_placeholder = st.empty()

    if not generate_clicked:
        output_placeholder.markdown(
            '<div class="quote-card" style="color:#5c7a8a;">awaiting input&hellip;<span class="quote-cursor"></span></div>',
            unsafe_allow_html=True,
        )

    st.markdown(
        """
        <div class="pulse-row">
            <div class="pulse-bar"></div><div class="pulse-bar"></div><div class="pulse-bar"></div>
            <div class="pulse-bar"></div><div class="pulse-bar"></div><div class="pulse-bar"></div>
            <div class="pulse-bar"></div><div class="pulse-bar"></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("</div>", unsafe_allow_html=True)

# --------------------------------------------------------------------------
# GENERATION
# --------------------------------------------------------------------------
if generate_clicked:
    if not artifacts_ready:
        output_placeholder.markdown(
            '<div class="quote-card" style="color:var(--magenta);">system offline &mdash; artifacts not loaded.</div>',
            unsafe_allow_html=True,
        )
    elif not seed_text.strip():
        output_placeholder.markdown(
            '<div class="quote-card" style="color:var(--magenta);">error: seed text is empty.</div>',
            unsafe_allow_html=True,
        )
    else:
        cleaned = clean_seed_text(seed_text)
        final_quote = generate_text(
            cleaned, num_words, model, tokenizer, max_len, placeholder=output_placeholder
        )
        output_placeholder.markdown(
            f'<div class="quote-card">{final_quote}</div>', unsafe_allow_html=True
        )

# --------------------------------------------------------------------------
# FOOTER
# --------------------------------------------------------------------------
st.markdown(
    """
    <div style="text-align:center; margin-top:2rem; color:#3c5866; font-size:0.7rem; letter-spacing:0.08em;">
        ORACLE.LSTM &nbsp;·&nbsp; keras sequential &nbsp;·&nbsp; trained on quotes corpus &nbsp;·&nbsp; greedy decoding
    </div>
    """,
    unsafe_allow_html=True,
)
