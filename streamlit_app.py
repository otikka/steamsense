"""
SteamSense – review intelligence for Steam games.
CS5079 Applied AI, Assessment 1, Task 1 (University of Aberdeen, 2026/27).

Streamlit front end for the deployed sentiment model. All heavy work (data collection, training,
model selection) happens in the notebook; this app only loads the exported artefacts.
"""
import html
import json
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ART = Path(__file__).parent / "artifacts"

st.set_page_config(page_title="SteamSense", page_icon="🎮", layout="wide")


# ----------------------------------------------------------------------------- loading
@st.cache_resource(show_spinner="Loading model…")
def load_model():
    return joblib.load(ART / "model.joblib")


@st.cache_data
def load_card():
    return json.loads((ART / "model_card.json").read_text())


@st.cache_data
def load_tables():
    games = pd.read_csv(ART / "games.csv")
    monthly = pd.read_csv(ART / "game_monthly.csv", parse_dates=["month"])
    aspects = pd.read_csv(ART / "game_aspects.csv")
    lexicon = json.loads((ART / "aspects.json").read_text())
    examples = json.loads((ART / "examples.json").read_text())
    return games, monthly, aspects, lexicon, examples


model = load_model()
card = load_card()
games, monthly, aspect_tbl, LEXICON, EXAMPLES = load_tables()
THRESHOLD = card["threshold"]

TAG_RE = re.compile(r"\[/?[a-z0-9=*]+\]", re.I)      # Steam BBCode such as [h1], [b], [url=...]
URL_RE = re.compile(r"https?://\S+")
WORD_RE = re.compile(r"[A-Za-z0-9']+")
SENT_RE = re.compile(r"(?<=[.!?])\s+|\n+|\s+(?:but|however|although|though|except)\s+", re.I)   # sentences, and clauses around contrast words


def clean(text: str) -> str:
    "Same cleaning as the training notebook: drop BBCode tags and URLs, squeeze whitespace."
    text = TAG_RE.sub(" ", text)
    text = URL_RE.sub(" ", text)
    return re.sub(r"\s+", " ", text).strip()


def predict_proba(texts):
    "P(recommended) for a list of raw review strings."
    cleaned = [clean(t) if clean(t) else "empty" for t in texts]
    return model.predict_proba(cleaned)[:, 1]


def verdict(p):
    return "Recommended" if p >= THRESHOLD else "Not recommended"


# ----------------------------------------------------------------------------- explanation
def word_attributions(text, max_words=120):
    """Occlusion explanation: how much does P(recommended) drop when each distinct word is removed?
    Positive score = the word pushes towards 'recommended'; negative = towards 'not recommended'."""
    words = WORD_RE.findall(text)[:max_words]
    if not words:
        return {}
    base = predict_proba([text])[0]
    uniq = list(dict.fromkeys(w.lower() for w in words if len(w) > 1))
    variants = []
    for u in uniq:
        variants.append(" ".join(w for w in words if w.lower() != u))
    probs = predict_proba(variants)
    return {u: float(base - p) for u, p in zip(uniq, probs)}


def highlight_html(text, attr):
    "Render the review with words shaded green (towards recommended) or red (towards not recommended)."
    if not attr:
        return html.escape(text)
    scale = max(abs(v) for v in attr.values()) or 1.0
    out = []
    for tok in re.split(r"(\s+)", text):
        key = re.sub(r"[^A-Za-z0-9']", "", tok).lower()
        v = attr.get(key)
        if v is None or abs(v) < 0.02 * scale:
            out.append(html.escape(tok))
            continue
        alpha = min(0.85, 0.15 + 0.7 * abs(v) / scale)
        colour = f"rgba(46,160,67,{alpha:.2f})" if v > 0 else f"rgba(220,53,69,{alpha:.2f})"
        out.append(f'<span style="background:{colour};border-radius:3px;padding:0 2px" title="{v:+.3f}">{html.escape(tok)}</span>')
    return "".join(out)


def aspect_mentions(text):
    "Split into sentences, tag each with the aspects it mentions, score each sentence with the model."
    sents = [s.strip() for s in SENT_RE.split(text) if s.strip()]
    rows = []
    if not sents:
        return pd.DataFrame(columns=["aspect", "sentence", "p_recommended"])
    probs = predict_proba(sents)
    for s, p in zip(sents, probs):
        low = s.lower()
        for aspect, kws in LEXICON.items():
            if any(re.search(rf"\b{re.escape(k)}\b", low) for k in kws):
                rows.append(dict(aspect=aspect, sentence=s, p_recommended=float(p)))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- UI helpers
def gauge(p):
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=100 * p, number={"suffix": "%", "font": {"size": 34}},
        title={"text": "P(recommended)", "font": {"size": 14}},
        gauge={"axis": {"range": [0, 100]}, "bar": {"color": "#2ea043" if p >= THRESHOLD else "#dc3545"},
               "threshold": {"line": {"color": "black", "width": 2}, "value": 100 * THRESHOLD},
               "steps": [{"range": [0, 100 * THRESHOLD], "color": "#fbe9eb"}, {"range": [100 * THRESHOLD, 100], "color": "#e6f4ea"}]},
    ))
    fig.update_layout(height=220, margin=dict(l=20, r=20, t=40, b=0))
    return fig


# ----------------------------------------------------------------------------- pages
st.sidebar.title("🎮 SteamSense")
page = st.sidebar.radio("Go to", ["Analyse a review", "Batch analysis", "Game dashboard", "About the model"])
st.sidebar.markdown("---")
st.sidebar.caption(f"Deployed model: **{card['model_name']}**  \nTrained on {card['n_train']:,} reviews from {card['n_games']} games  \n"
                   f"Held-out macro F1 {card['test_macro_f1']:.3f} · AUROC {card['test_auroc']:.3f}")

if page == "Analyse a review":
    st.title("Analyse a review")
    st.write("Paste a Steam review. SteamSense predicts whether the writer would recommend the game, shows which words "
             "drove the decision, and picks out what the review says about specific aspects of the game.")
    col_a, col_b = st.columns([3, 1])
    with col_b:
        ex = st.selectbox("Try an example", ["(write your own)"] + [e["label"] for e in EXAMPLES])
    default = next((e["text"] for e in EXAMPLES if e["label"] == ex), "")
    with col_a:
        text = st.text_area("Review text", value=default, height=160, placeholder="e.g. Great story and combat, but it crashes every hour on my PC…")
    if st.button("Analyse", type="primary", disabled=not text.strip()):
        p = float(predict_proba([text])[0])
        c1, c2 = st.columns([1, 2])
        with c1:
            st.plotly_chart(gauge(p), width="stretch")
            st.markdown(f"### {'👍' if p >= THRESHOLD else '👎'} {verdict(p)}")
            st.caption(f"Decision threshold {THRESHOLD:.2f}, tuned on validation data for macro F1.")
        with c2:
            st.subheader("Why?")
            attr = word_attributions(clean(text))
            st.markdown(f'<div style="line-height:1.9;font-size:1.05rem">{highlight_html(clean(text), attr)}</div>', unsafe_allow_html=True)
            st.caption("Green words push towards *recommended*, red towards *not recommended*. Shade = how much the prediction "
                       "changes when that word is removed (occlusion analysis).")
            if attr:
                top = sorted(attr.items(), key=lambda kv: -abs(kv[1]))[:8]
                tdf = pd.DataFrame(top, columns=["word", "effect on P(recommended)"])
                fig = px.bar(tdf, x="effect on P(recommended)", y="word", orientation="h",
                             color=tdf["effect on P(recommended)"] > 0, color_discrete_map={True: "#2ea043", False: "#dc3545"})
                fig.update_layout(showlegend=False, height=260, margin=dict(l=0, r=0, t=10, b=0), yaxis=dict(autorange="reversed"))
                st.plotly_chart(fig, width="stretch")
        asp = aspect_mentions(clean(text))
        st.subheader("Aspects mentioned")
        if asp.empty:
            st.info("No specific aspect (performance, story, multiplayer, price, …) detected in this review.")
        else:
            asp["sentiment"] = np.where(asp["p_recommended"] >= THRESHOLD, "positive", "negative")
            st.dataframe(asp[["aspect", "sentiment", "p_recommended", "sentence"]].round(3), width="stretch", hide_index=True)

elif page == "Batch analysis":
    st.title("Batch analysis")
    st.write("Upload a CSV with a `review` column (any other columns are kept), or paste one review per line. "
             "Useful for a developer triaging a week of feedback or a player scanning reviews of a game on sale.")
    up = st.file_uploader("CSV file", type=["csv"])
    pasted = st.text_area("…or paste reviews, one per line", height=120)
    df = None
    if up is not None:
        df = pd.read_csv(up)
        if "review" not in df.columns:
            st.error("The CSV needs a column called `review`.")
            df = None
    elif pasted.strip():
        df = pd.DataFrame({"review": [l for l in pasted.splitlines() if l.strip()]})
    if df is not None and st.button("Run", type="primary"):
        df = df.copy()
        df["p_recommended"] = predict_proba(df["review"].astype(str).tolist())
        df["verdict"] = np.where(df["p_recommended"] >= THRESHOLD, "Recommended", "Not recommended")
        share = (df["verdict"] == "Recommended").mean()
        c1, c2, c3 = st.columns(3)
        c1.metric("Reviews", f"{len(df):,}")
        c2.metric("Predicted recommended", f"{100 * share:.1f}%")
        c3.metric("Mean confidence", f"{df['p_recommended'].mean():.2f}")
        fig = px.histogram(df, x="p_recommended", nbins=25, color="verdict", color_discrete_map={"Recommended": "#2ea043", "Not recommended": "#dc3545"},
                           labels={"p_recommended": "P(recommended)"})
        fig.add_vline(x=THRESHOLD, line_dash="dash")
        fig.update_layout(height=300, margin=dict(l=0, r=0, t=10, b=0))
        st.plotly_chart(fig, width="stretch")
        # aspect roll-up over the batch
        rows = []
        for t in df["review"].astype(str).head(2000):
            a = aspect_mentions(clean(t))
            if not a.empty:
                rows.append(a)
        if rows:
            agg = pd.concat(rows).groupby("aspect").agg(mentions=("sentence", "size"), share_positive=("p_recommended", lambda s: float((s >= THRESHOLD).mean()))).reset_index()
            agg = agg.sort_values("mentions", ascending=False)
            fig2 = px.bar(agg, x="aspect", y="mentions", color="share_positive", color_continuous_scale="RdYlGn", range_color=(0, 1),
                          labels={"share_positive": "share positive"})
            fig2.update_layout(height=300, margin=dict(l=0, r=0, t=10, b=0))
            st.subheader("What the batch talks about")
            st.plotly_chart(fig2, width="stretch")
        st.dataframe(df.sort_values("p_recommended").round(3), width="stretch", hide_index=True)
        st.download_button("Download results as CSV", df.to_csv(index=False).encode(), "steamsense_results.csv", "text/csv")

elif page == "Game dashboard":
    st.title("Game dashboard")
    st.write("How a game's reception has moved over time, and which aspects players praise or complain about. "
             "Built from the reviews collected for training; *actual* is the reviewers' own thumbs, *model* is SteamSense's prediction on the same text.")
    name = st.selectbox("Game", games.sort_values("game")["game"].tolist())
    g = games[games["game"] == name].iloc[0]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Reviews collected", f"{int(g['n_reviews']):,}")
    c2.metric("Actual % recommended", f"{100 * g['share_positive']:.1f}%")
    c3.metric("Model % recommended", f"{100 * g['share_predicted_positive']:.1f}%")
    c4.metric("Median playtime at review", f"{g['median_playtime_h']:.0f} h")
    m = monthly[monthly["game"] == name].sort_values("month")
    if len(m):
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=m["month"], y=100 * m["share_positive"], mode="lines+markers", name="actual (thumbs up)"))
        fig.add_trace(go.Scatter(x=m["month"], y=100 * m["share_predicted_positive"], mode="lines", name="model prediction", line=dict(dash="dash")))
        fig.add_trace(go.Bar(x=m["month"], y=m["n"], name="reviews per month", yaxis="y2", opacity=0.25))
        fig.update_layout(height=380, yaxis=dict(title="% recommended", range=[0, 100]), yaxis2=dict(title="reviews", overlaying="y", side="right", showgrid=False),
                          legend=dict(orientation="h", y=1.1), margin=dict(l=0, r=0, t=10, b=0))
        st.plotly_chart(fig, width="stretch")
    a = aspect_tbl[aspect_tbl["game"] == name].sort_values("mentions", ascending=False)
    if len(a):
        st.subheader("Aspects")
        fig2 = px.bar(a, x="aspect", y="mentions", color="share_positive", color_continuous_scale="RdYlGn", range_color=(0, 1),
                      labels={"share_positive": "share positive", "mentions": "sentences mentioning it"})
        fig2.update_layout(height=320, margin=dict(l=0, r=0, t=10, b=0))
        st.plotly_chart(fig2, width="stretch")
        best, worst = a.sort_values("share_positive").iloc[-1], a.sort_values("share_positive").iloc[0]
        st.write(f"Players are most positive about **{best['aspect']}** ({100 * best['share_positive']:.0f}% positive) and most critical of "
                 f"**{worst['aspect']}** ({100 * worst['share_positive']:.0f}% positive).")

else:
    st.title("About the model")
    st.markdown(card["description_md"])
    st.subheader("Candidate models")
    cand = pd.DataFrame(card["candidates"])
    st.dataframe(cand, width="stretch", hide_index=True)
    st.markdown(card["choice_md"])
    st.subheader("Dataset")
    st.markdown(card["data_md"])
    fig = px.bar(games.sort_values("n_reviews", ascending=False).head(40), x="game", y="n_reviews", color="share_positive",
                 color_continuous_scale="RdYlGn", range_color=(0, 1), labels={"n_reviews": "reviews", "share_positive": "% recommended"})
    fig.update_layout(height=360, margin=dict(l=0, r=0, t=10, b=0), xaxis_tickangle=-45)
    st.plotly_chart(fig, width="stretch")
    st.subheader("Limitations")
    st.markdown(card["limitations_md"])
