import os
import pickle
import streamlit as st
import pandas as pd
from train import predict_term, train_and_save, normalize_text

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model.pkl")

st.set_page_config(
    page_title="AI Terminology Tutor",
    layout="centered",
)

# Natural, minimalist styling with a warm nude/beige background and zero emojis
st.markdown(
    """
    <style>
    /* Main app background and typography */
    .stApp {
        background-color: #F3EAE2;
        color: #2C221E;
    }
    header[data-testid="stHeader"] {
        background-color: #F3EAE2;
    }
    h1, h2, h3, p, label, .stMarkdown {
        color: #2C221E !important;
        font-family: 'Georgia', 'Times New Roman', serif;
    }
    /* Text input styling */
    .stTextInput > div > div > input {
        background-color: #FAF6F2 !important;
        color: #2C221E !important;
        border: 1px solid #CBB8A9 !important;
        border-radius: 8px !important;
        padding: 10px 14px !important;
    }
    /* Quick sample term buttons */
    .stButton > button {
        background-color: #E8D8CC !important;
        color: #3D2E28 !important;
        border: 1px solid #CBB8A9 !important;
        border-radius: 6px !important;
        font-size: 0.85rem !important;
        font-weight: 500 !important;
        transition: all 0.2s ease;
    }
    .stButton > button:hover {
        background-color: #DBC5B5 !important;
        border-color: #A88E7B !important;
        color: #1F1714 !important;
    }
    /* Definition card */
    .def-card {
        background-color: #FAF6F2;
        border: 1px solid #D8C7B8;
        border-left: 5px solid #8C6D58;
        border-radius: 10px;
        padding: 26px;
        margin-top: 14px;
        margin-bottom: 18px;
        color: #2C221E;
        box-shadow: 0 3px 10px rgba(74, 55, 43, 0.06);
    }
    .term-title {
        font-size: 1.6rem;
        font-weight: 700;
        color: #3D2E28;
        margin-bottom: 6px;
        font-family: 'Georgia', serif;
    }
    .category-badge {
        display: inline-block;
        background-color: #E8D8CC;
        color: #4A3830;
        padding: 4px 12px;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        letter-spacing: 0.03em;
        margin-bottom: 16px;
    }
    .def-label {
        font-size: 0.78rem;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: #7A6354;
        font-weight: 600;
        margin-top: 12px;
        margin-bottom: 4px;
        font-family: sans-serif;
    }
    .def-text {
        font-size: 1.12rem;
        line-height: 1.65;
        color: #2C221E;
        margin-bottom: 14px;
    }
    .analogy-box {
        background-color: #F1E6DC;
        border-radius: 8px;
        padding: 12px 16px;
        font-size: 0.98rem;
        color: #4A3830;
        border: 1px solid #DFCFC2;
        line-height: 1.55;
    }
    .match-notice {
        background-color: #EAE0D5;
        border: 1px solid #D2C0B0;
        color: #4A3830;
        padding: 10px 14px;
        border-radius: 8px;
        font-size: 0.92rem;
        margin-top: 8px;
        margin-bottom: 8px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_trained_model():
    if not os.path.exists(MODEL_PATH):
        return train_and_save()
    try:
        with open(MODEL_PATH, "rb") as f:
            artifact = pickle.load(f)
        if "mlp_model" not in artifact or "df" not in artifact:
            return train_and_save()
        return artifact
    except Exception:
        return train_and_save()


artifact = load_trained_model()
df_terms = artifact["df"]
metrics = artifact.get("metrics", {})

# Header
st.title("AI Terminology Reference")
st.write(
    "Enter any Artificial Intelligence, Machine Learning, or Deep Learning term below "
    "(including variations with spaces or spelling differences such as "
    "`back propagation`, `backprop`, or `gradint descent`) for a clear, concise definition."
)
st.caption(
    f"Indexed across {len(df_terms):,} technical concepts from the Google Machine Learning Glossary "
    "and 16,275 keyphrases from the J0nasW/AI-Dictionary dataset."
)

# Quick example buttons
st.caption("Suggested terms:")
quick_terms = [
    "back propagation",
    "gradient descent",
    "overfitting",
    "transformer",
    "conv net",
    "RAG",
    "hallucination",
    "epoch",
]

if "student_query" not in st.session_state:
    st.session_state.student_query = "back propagation"

cols = st.columns(4)
for i, sample in enumerate(quick_terms):
    if cols[i % 4].button(sample, key=f"btn_{sample}", use_container_width=True):
        st.session_state.student_query = sample

# Search Input Box
query = st.text_input(
    "Search a technical term:",
    value=st.session_state.student_query,
    placeholder="e.g., back propagation, overfitting, attention mechanism, LSTM, F1 score...",
)

if query.strip():
    predictions = predict_term(query, artifact, top_k=3)
    if predictions:
        top = predictions[0]
        confidence_pct = top["confidence"] * 100

        # Show typo / alias auto-match notification if query differs from canonical term
        if normalize_text(query) != normalize_text(top["term"]):
            st.markdown(
                f'<div class="match-notice">'
                f'Showing closest match for <strong>"{query.strip()}"</strong>: '
                f'<strong>{top["term"]}</strong> ({confidence_pct:.0f}% match)'
                f'</div>',
                unsafe_allow_html=True,
            )

        analogy_html = ""
        if top.get("analogy") and str(top["analogy"]).strip() and str(top["analogy"]) != "nan":
            analogy_html = f"""
                <div class="def-label">Additional Context</div>
                <div class="analogy-box">{top['analogy']}</div>
            """

        # Render the Simple Definition Card
        st.markdown(
            f"""
            <div class="def-card">
                <div class="term-title">{top['term']}</div>
                <span class="category-badge">{top['category']} &nbsp;|&nbsp; Match Confidence: {confidence_pct:.0f}%</span>
                <div class="def-label">Definition</div>
                <div class="def-text">{top['simple_definition']}</div>
                {analogy_html}
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.caption(
            f"**Recognized Variations:** {top['aliases']}  \n"
            f"**Source:** {top.get('source', 'Google ML Glossary + J0nasW/AI-Dictionary')}"
        )

        # Show other close matches in case the student was looking for a related term
        if len(predictions) > 1:
            with st.expander("View Related or Alternative Matches"):
                for rank, item in enumerate(predictions, start=1):
                    st.markdown(
                        f"**{rank}. {item['term']}** *({item['category']} — {item['confidence']*100:.0f}% match)*  \n"
                        f"{item['simple_definition']}"
                    )
else:
    st.write("Enter an AI or Machine Learning term above to view its definition.")

st.divider()

# Bottom tabs for Model Details & Full AI Dictionary Explorer
tab1, tab2 = st.tabs(["Glossary Index", "Model Architecture & Evaluation"])

with tab1:
    st.subheader(f"Complete Glossary ({len(df_terms):,} Terms)")
    categories = ["All Categories"] + sorted(df_terms["category"].dropna().unique().tolist())
    selected_cat = st.selectbox("Filter by Domain:", categories)

    if selected_cat == "All Categories":
        filtered_df = df_terms
    else:
        filtered_df = df_terms[df_terms["category"] == selected_cat]

    display_cols = [c for c in ["term", "category", "simple_definition", "aliases", "source"] if c in filtered_df.columns]
    st.dataframe(
        filtered_df[display_cols],
        use_container_width=True,
        hide_index=True,
    )

with tab2:
    st.subheader("Model Architecture")
    st.markdown(
        """
        1. **Dataset Foundation:**
           - **Google Machine Learning Glossary:** Provides 730+ foundational definitions across Machine Learning, Deep Learning, NLP, Computer Vision, and Data Science.
           - **J0nasW/AI-Dictionary (Hugging Face):** Cross-referenced with 16,275 keyphrases to map alternative spacings and spelling variations.
        2. **Character N-Gram TF-IDF Vectorizer (2–5 char_wb):** Encodes subword character patterns so spacing variations (`back propagation` vs. `backpropagation`) and spelling errors (`bakcpropagation`, `gradint descent`) map to similar representations.
        3. **Multi-Layer Perceptron (MLPClassifier):** A two-layer `(128, 64)` ReLU neural network trained on augmented terminology queries.
        4. **Word N-Gram + Sequence Alignment:** Combines neural probability scores with character/word cosine similarity and edit-distance ratio.
        """
    )

    if metrics:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Terms Indexed", f"{metrics.get('num_terms', len(df_terms)):,}")
        c2.metric("Training Queries", f"{metrics.get('num_training_samples', 0):,}")
        c3.metric("Top-1 Accuracy", f"{metrics.get('benchmark_top1_accuracy', 1.0)*100:.1f}%")
        c4.metric("Top-3 Accuracy", f"{metrics.get('benchmark_top3_accuracy', 1.0)*100:.1f}%")

        if "eval_table" in metrics:
            st.write("**Evaluation on Spelling & Spacing Variations:**")
            eval_df = metrics["eval_table"].copy()
            if "Correct" in eval_df.columns:
                eval_df["Correct"] = eval_df["Correct"].replace({"✅": "Pass", "❌": "Fail"})
            st.dataframe(eval_df, use_container_width=True, hide_index=True)
