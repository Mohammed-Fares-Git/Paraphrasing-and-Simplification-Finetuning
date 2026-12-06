# =============================================================================
# app.py — Paraphrase & Simplification de Phrases (French NLP Mini-Projet)
# Fine-tuning Seq2Seq (mT5-small / BARThez) sur CATIE-AQ/frenchPARAPHRASE
# =============================================================================

import streamlit as st
import torch
import numpy as np
import os
import time
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from sentence_transformers import SentenceTransformer
import pandas as pd

# -----------------------------------------------------------------------------
# Page configuration — must be the first Streamlit call
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Paraphrase & Simplification FR",
    page_icon="🔄",
    layout="wide",
    initial_sidebar_state="expanded"
)

# -----------------------------------------------------------------------------
# Custom CSS
# -----------------------------------------------------------------------------
st.markdown("""
<style>
    /* ---- Global font & background ---- */
    html, body, [class*="css"] {
        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
    }
    .main { background-color: #f7f8fc; }

    /* ---- Metric badges ---- */
    .metric-badge {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 0.8rem;
        font-weight: 600;
        margin-right: 6px;
    }
    .badge-green  { background: #c6f6d5; color: #276749; }
    .badge-yellow { background: #fefcbf; color: #744210; }
    .badge-blue   { background: #bee3f8; color: #2a4365; }
    .badge-purple { background: #e9d8fd; color: #44337a; }

    /* ---- Example chip buttons ---- */
    .stButton > button {
        border-radius: 20px !important;
        font-size: 0.82rem !important;
        padding: 4px 14px !important;
    }

    /* ---- Generate primary button ---- */
    div[data-testid="stButton"] button[kind="primary"] {
        background: linear-gradient(135deg, #6366f1, #8b5cf6) !important;
        border: none !important;
        border-radius: 8px !important;
        font-weight: 700 !important;
        font-size: 1rem !important;
        padding: 0.6rem 2rem !important;
    }

    /* ---- Sidebar ---- */
    [data-testid="stSidebar"] {
        background-color: #1e293b;
    }
    [data-testid="stSidebar"] * {
        color: #e2e8f0 !important;
    }

    /* ---- Cards ---- */
    .result-card {
        background: white;
        border-radius: 10px;
        padding: 1.2rem;
        margin: 0.8rem 0;
        box-shadow: 0 2px 8px rgba(0,0,0,0.1);
    }

    /* ---- Status bar ---- */
    .status-bar {
        background: #1e293b;
        border-radius: 8px;
        padding: 0.6rem 1.2rem;
        margin-bottom: 1rem;
        display: flex;
        align-items: center;
        gap: 1rem;
    }
</style>
""", unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# Constants
# -----------------------------------------------------------------------------
COLORS = ["#6366f1", "#8b5cf6", "#ec4899", "#f59e0b", "#10b981",
          "#3b82f6", "#ef4444", "#14b8a6"]

EXAMPLE_SENTENCES = [
    "Les résultats financiers de l'entreprise ont considérablement diminué au cours du dernier trimestre.",
    "Il est impératif que nous prenions des mesures rigoureuses afin de réduire notre empreinte carbone.",
    "La mise en œuvre de nouvelles technologies permet d'améliorer significativement la productivité des employés.",
    "Le gouvernement a annoncé une série de réformes économiques visant à stimuler la croissance nationale.",
    "Bien que la situation semble désespérée, une solution inattendue pourrait se présenter dans les prochains jours.",
    "Les chercheurs ont démontré que l'exercice physique régulier contribue à améliorer les fonctions cognitives.",
]

# -----------------------------------------------------------------------------
# Helper: resolve locally available fine-tuned model directories
# -----------------------------------------------------------------------------
def resolve_model_paths():
    """Scan candidate paths for locally saved fine-tuned models."""
    candidate_paths = [
        "/kaggle/working/models/mt5_paraphrase_french",
        "/kaggle/working/models/barthez_paraphrase_french",
        "./models/mt5_paraphrase_french",
        "./models/barthez_paraphrase_french",
        "models/mt5_paraphrase_french",
        "models/barthez_paraphrase_french",
    ]
    available = []
    for p in candidate_paths:
        if Path(p).exists() and (Path(p) / "config.json").exists():
            available.append(p)
    return available


# -----------------------------------------------------------------------------
# Cached model loading
# -----------------------------------------------------------------------------
@st.cache_resource
def load_models(
    model_path_or_id: str,
    sem_model_name: str = "paraphrase-multilingual-MiniLM-L12-v2"
):
    """Load the Seq2Seq model and the semantic embedding model (cached)."""
    # ── Seq2Seq model ──────────────────────────────────────────────────────
    tokenizer = AutoTokenizer.from_pretrained(model_path_or_id)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_path_or_id)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    model.eval()

    # ── Semantic similarity model ──────────────────────────────────────────
    sem_model = SentenceTransformer(sem_model_name)

    return tokenizer, model, sem_model, device


def count_parameters(model) -> int:
    """Return total number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# -----------------------------------------------------------------------------
# Paraphrase generation
# -----------------------------------------------------------------------------
def generate_paraphrases(
    sentence: str,
    tokenizer,
    model,
    sem_model,
    device: str,
    num_proposals: int = 4,
    method: str = "diverse_beam",
    prefix: str = "paraphrase: ",
    max_length: int = 128,
    diversity_penalty: float = 1.2,
    temperature: float = 0.85,
    top_p: float = 0.92,
) -> pd.DataFrame:
    """Generate multiple paraphrase proposals and rank by semantic similarity."""
    input_text = prefix + sentence.strip()
    encoded = tokenizer(
        input_text,
        return_tensors="pt",
        max_length=max_length,
        truncation=True
    ).to(device)

    with torch.no_grad():
        if method == "diverse_beam":
            num_beams = max(num_proposals * 2, 6)
            num_beam_groups = num_proposals
            # Ensure num_beams is divisible by num_beam_groups
            while num_beams % num_beam_groups != 0:
                num_beams += 1
            outputs = model.generate(
                **encoded,
                max_length=max_length,
                num_beams=num_beams,
                num_beam_groups=num_beam_groups,
                num_return_sequences=num_proposals,
                diversity_penalty=diversity_penalty,
                no_repeat_ngram_size=3,
                early_stopping=True,
            )
        else:  # nucleus_sampling
            outputs = model.generate(
                **encoded,
                max_length=max_length,
                do_sample=True,
                temperature=temperature,
                top_p=top_p,
                top_k=50,
                num_return_sequences=num_proposals,
                no_repeat_ngram_size=3,
            )

    proposals = tokenizer.batch_decode(outputs, skip_special_tokens=True)

    # ── Deduplicate & filter trivial copies ────────────────────────────────
    unique = []
    for p in proposals:
        p = p.strip()
        if p and p.lower() != sentence.lower() and p not in unique:
            unique.append(p)

    if not unique:
        return pd.DataFrame({
            "#": [1],
            "Paraphrase Générée": ["Aucune paraphrase valide générée."],
            "Score Sémantique": [0.0],
            "Score %": ["0.0%"]
        })

    # ── Semantic similarity ────────────────────────────────────────────────
    src_emb = sem_model.encode(sentence, convert_to_tensor=True)
    records = []
    for i, prop in enumerate(unique):
        prop_emb = sem_model.encode(prop, convert_to_tensor=True)
        cos = torch.cosine_similarity(
            src_emb.unsqueeze(0), prop_emb.unsqueeze(0)
        ).item()
        records.append({
            "#": i + 1,
            "Paraphrase Générée": prop,
            "Score Sémantique": round(cos, 4),
            "Score %": f"{cos * 100:.1f}%"
        })

    df = (
        pd.DataFrame(records)
        .sort_values("Score Sémantique", ascending=False)
        .reset_index(drop=True)
    )
    df["#"] = range(1, len(df) + 1)
    return df


# =============================================================================
# ── SIDEBAR ──────────────────────────────────────────────────────────────────
# =============================================================================
available_models = resolve_model_paths()

with st.sidebar:
    st.title("⚙️ Configuration du Modèle")

    # ── Model selection ────────────────────────────────────────────────────
    if available_models:
        model_options = available_models + ["🌐 Depuis HuggingFace (zero-shot)"]
        selected = st.selectbox("Modèle chargé", model_options)

        if selected == "🌐 Depuis HuggingFace (zero-shot)":
            hf_model_id = st.text_input(
                "ID du modèle HuggingFace", value="google/mt5-small"
            )
            model_path = hf_model_id
            prefix = "paraphrase: "
        else:
            model_path = selected
            # Auto-detect prefix: mT5 uses a task prefix; BARThez does not
            prefix = "paraphrase: " if "mt5" in model_path.lower() else ""
    else:
        st.warning("⚠️ Aucun modèle fine-tuné local trouvé.")
        st.info("Vous pouvez charger un modèle directement depuis HuggingFace.")
        hf_model_id = st.text_input(
            "ID du modèle HuggingFace", value="google/mt5-small"
        )
        model_path = hf_model_id
        prefix = "paraphrase: "

    st.divider()

    # ── Generation parameters ──────────────────────────────────────────────
    num_proposals = st.slider("Nombre de propositions", 1, 8, 4)

    method_label = st.radio(
        "Méthode de génération",
        ["Diverse Beam Search", "Nucleus Sampling (Top-p)"]
    )
    method = (
        "diverse_beam"
        if method_label == "Diverse Beam Search"
        else "nucleus_sampling"
    )

    max_length = st.slider(
        "Longueur maximale (tokens)", 64, 256, 128, step=16
    )

    if method == "diverse_beam":
        diversity_penalty = st.slider(
            "Pénalité de diversité", 0.5, 2.5, 1.2, step=0.1
        )
        temperature = 0.85
        top_p = 0.92
    else:
        diversity_penalty = 1.2
        temperature = st.slider(
            "Température", 0.5, 1.5, 0.85, step=0.05
        )
        top_p = st.slider("Top-p", 0.5, 1.0, 0.92, step=0.01)

    st.divider()

    # ── About ──────────────────────────────────────────────────────────────
    st.markdown("### ℹ️ À propos")
    st.markdown("""
**Projet NLP — Paraphrase FR**  
Dataset: `CATIE-AQ/frenchPARAPHRASE`  
Modèle: mT5-small / BARThez  
Framework: HuggingFace Transformers  
    """)


# =============================================================================
# ── HEADER ───────────────────────────────────────────────────────────────────
# =============================================================================
st.markdown("""
<div style="background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
            padding: 2rem; border-radius: 12px; margin-bottom: 2rem;">
    <h1 style="color: white; margin: 0; font-size: 2.2rem;">
        🔄 Paraphrase &amp; Simplification de Phrases
    </h1>
    <p style="color: #a0aec0; margin: 0.5rem 0 0 0; font-size: 1.1rem;">
        Projet NLP • Fine-tuning Seq2Seq sur
        <code style="color:#63b3ed;">CATIE-AQ/frenchPARAPHRASE</code>
    </p>
</div>
""", unsafe_allow_html=True)


# =============================================================================
# ── LOAD MODEL ───────────────────────────────────────────────────────────────
# =============================================================================
tokenizer = model = sem_model = device = None
model_loaded = False
load_error = None

try:
    with st.spinner(f"⏳ Chargement du modèle `{model_path}`…"):
        tokenizer, model, sem_model, device = load_models(model_path)
    model_loaded = True
except Exception as e:
    load_error = str(e)


# ── Model status bar ──────────────────────────────────────────────────────────
if model_loaded:
    gpu_badge = (
        '<span class="metric-badge badge-green">🟢 GPU disponible</span>'
        if device == "cuda"
        else '<span class="metric-badge badge-yellow">🟡 CPU uniquement</span>'
    )
    n_params = count_parameters(model)
    params_str = f"{n_params / 1e6:.1f}M params"
    model_name = Path(model_path).name if Path(model_path).exists() else model_path

    st.markdown(f"""
    <div style="background:#1e293b; border-radius:8px; padding:0.6rem 1.2rem;
                margin-bottom:1rem; display:flex; align-items:center; gap:1rem;
                flex-wrap:wrap;">
        {gpu_badge}
        <span class="metric-badge badge-blue">🤖 {model_name}</span>
        <span class="metric-badge badge-purple">⚙️ {params_str}</span>
        <span class="metric-badge badge-green">✅ Modèle chargé</span>
    </div>
    """, unsafe_allow_html=True)
else:
    st.error(f"❌ Impossible de charger le modèle : {load_error}")
    st.info(
        "Vérifiez le chemin du modèle dans la barre latérale ou "
        "assurez-vous d'avoir une connexion internet pour charger depuis HuggingFace."
    )


# =============================================================================
# ── MAIN LAYOUT ──────────────────────────────────────────────────────────────
# =============================================================================

# ── Session state initialisation ──────────────────────────────────────────────
if "input_sentence" not in st.session_state:
    st.session_state.input_sentence = ""
if "results_df" not in st.session_state:
    st.session_state.results_df = None
if "gen_time" not in st.session_state:
    st.session_state.gen_time = 0.0

col_left, col_right = st.columns([2, 1])

# =============================================================================
# LEFT COLUMN — Input & Results
# =============================================================================
with col_left:
    st.markdown("### 📝 Phrase d'entrée")

    input_sentence = st.text_area(
        label="Entrez une phrase complexe en français…",
        value=st.session_state.input_sentence,
        height=120,
        placeholder=(
            "Ex : Les résultats financiers de l'entreprise ont considérablement "
            "diminué au cours du dernier trimestre."
        ),
        key="text_area_input",
    )
    # Sync session state
    st.session_state.input_sentence = input_sentence

    # ── Generate button ────────────────────────────────────────────────────
    generate_clicked = st.button(
        "🚀 Générer des paraphrases",
        type="primary",
        use_container_width=True,
        disabled=not model_loaded,
    )

    # ── Generation logic ───────────────────────────────────────────────────
    if generate_clicked:
        sentence = st.session_state.input_sentence.strip()
        if not sentence:
            st.warning("⚠️ Veuillez entrer une phrase avant de générer.")
        else:
            try:
                with st.spinner("⏳ Génération des paraphrases en cours…"):
                    t0 = time.time()
                    df = generate_paraphrases(
                        sentence=sentence,
                        tokenizer=tokenizer,
                        model=model,
                        sem_model=sem_model,
                        device=device,
                        num_proposals=num_proposals,
                        method=method,
                        prefix=prefix,
                        max_length=max_length,
                        diversity_penalty=diversity_penalty,
                        temperature=temperature,
                        top_p=top_p,
                    )
                    elapsed = time.time() - t0
                st.session_state.results_df = df
                st.session_state.gen_time = elapsed
            except Exception as e:
                st.error(f"❌ Erreur lors de la génération : {e}")

    # ── Results display ────────────────────────────────────────────────────
    if st.session_state.results_df is not None:
        df = st.session_state.results_df
        n = len(df)
        elapsed = st.session_state.gen_time

        # Success banner
        st.success(f"✅ {n} paraphrase(s) générée(s) en {elapsed:.2f}s")

        st.markdown("### 📋 Propositions de paraphrases")

        # Cards for each proposal
        for _, row in df.iterrows():
            rank  = int(row["#"])
            para  = row["Paraphrase Générée"]
            score = float(row["Score Sémantique"])
            color = COLORS[(rank - 1) % len(COLORS)]

            card_html = f"""
<div style="background: white; border-radius: 10px; padding: 1.2rem;
     margin: 0.8rem 0; box-shadow: 0 2px 8px rgba(0,0,0,0.1);
     border-left: 4px solid {color};">
    <div style="display: flex; justify-content: space-between;
                align-items: center; margin-bottom: 0.5rem;">
        <span style="background: {color}; color: white; padding: 2px 10px;
                     border-radius: 20px; font-size: 0.8rem; font-weight: bold;">
            Proposition #{rank}
        </span>
        <span style="color: {color}; font-weight: bold; font-size: 1rem;">
            {score:.2%}
        </span>
    </div>
    <p style="margin: 0; font-size: 1.05rem; color: #2d3748; line-height: 1.6;">
        {para}
    </p>
    <div style="margin-top: 0.5rem; background: #e2e8f0;
                border-radius: 5px; height: 6px;">
        <div style="background: {color}; width: {score * 100:.1f}%;
                    height: 100%; border-radius: 5px;"></div>
    </div>
</div>
"""
            st.markdown(card_html, unsafe_allow_html=True)

        # ── Score bar chart ────────────────────────────────────────────────
        st.markdown("### 📊 Scores sémantiques")
        chart_df = df[["#", "Score Sémantique"]].copy()
        chart_df = chart_df.set_index("#")
        st.bar_chart(chart_df, height=250)

        # ── Download CSV ───────────────────────────────────────────────────
        csv_data = df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="⬇️ Télécharger les résultats (CSV)",
            data=csv_data,
            file_name="paraphrases.csv",
            mime="text/csv",
        )


# =============================================================================
# RIGHT COLUMN — Stats & Examples
# =============================================================================
with col_right:
    st.markdown("### 💡 Exemples de phrases")
    st.markdown(
        "<p style='color:#718096; font-size:0.88rem;'>"
        "Cliquez pour remplir le champ de saisie :</p>",
        unsafe_allow_html=True,
    )

    for ex in EXAMPLE_SENTENCES:
        # Show truncated label on button; full text goes into textarea
        label = ex[:55] + "…" if len(ex) > 55 else ex
        if st.button(label, key=f"ex_{ex[:20]}"):
            st.session_state.input_sentence = ex
            # Clear previous results when a new example is selected
            st.session_state.results_df = None
            st.rerun()

    st.divider()

    # ── Quick stats card ───────────────────────────────────────────────────
    st.markdown("### 📈 Informations")
    st.markdown(f"""
<div style="background: white; border-radius: 10px; padding: 1rem;
            box-shadow: 0 2px 6px rgba(0,0,0,0.08);">
    <p style="margin: 0 0 0.4rem 0; color: #4a5568; font-size: 0.88rem;">
        <b>Méthode :</b> {method_label}
    </p>
    <p style="margin: 0 0 0.4rem 0; color: #4a5568; font-size: 0.88rem;">
        <b>Propositions :</b> {num_proposals}
    </p>
    <p style="margin: 0 0 0.4rem 0; color: #4a5568; font-size: 0.88rem;">
        <b>Longueur max :</b> {max_length} tokens
    </p>
    <p style="margin: 0 0 0.4rem 0; color: #4a5568; font-size: 0.88rem;">
        <b>Préfixe :</b> <code>{prefix if prefix else "(aucun)"}</code>
    </p>
    <p style="margin: 0; color: #4a5568; font-size: 0.88rem;">
        <b>Device :</b>
        <code>{"cuda" if (model_loaded and device == "cuda") else "cpu"}</code>
    </p>
</div>
""", unsafe_allow_html=True)

    # Show last results summary if available
    if st.session_state.results_df is not None:
        df = st.session_state.results_df
        best_score = df["Score Sémantique"].max()
        avg_score  = df["Score Sémantique"].mean()
        st.divider()
        st.markdown("### 🏆 Résumé des résultats")
        col_a, col_b = st.columns(2)
        col_a.metric("Meilleur score", f"{best_score:.2%}")
        col_b.metric("Score moyen",    f"{avg_score:.2%}")


# =============================================================================
# ── FOOTER ───────────────────────────────────────────────────────────────────
# =============================================================================
st.markdown("""
---
<div style="text-align: center; color: #718096; font-size: 0.85rem; padding: 1rem;">
    Projet 17 — Paraphrase &amp; Simplification de Phrases | NLP Mini-Projet | FARES MOHAMMED
</div>
""", unsafe_allow_html=True)
