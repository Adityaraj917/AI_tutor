import streamlit as st, pandas as pd, numpy as np, joblib, json, random, os, re, time
import html as ihtml
import plotly.express as px
from datetime import datetime
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import CountVectorizer, ENGLISH_STOP_WORDS
from tutor_utils import option_features

st.set_page_config(page_title="AI Tutor", page_icon="🎓", layout="wide")

st.markdown("""<style>
@keyframes fadeUp{from{opacity:0;transform:translateY(14px)}to{opacity:1;transform:none}}
@keyframes pop{0%{transform:scale(.6);opacity:0}60%{transform:scale(1.07)}100%{transform:scale(1);opacity:1}}
@keyframes shake{0%,100%{transform:translateX(0)}20%,60%{transform:translateX(-8px)}40%,80%{transform:translateX(8px)}}
@keyframes slideIn{from{opacity:0;transform:translateX(-26px)}to{opacity:1;transform:none}}
@keyframes gradientMove{0%{background-position:0% 50%}50%{background-position:100% 50%}100%{background-position:0% 50%}}
@keyframes pulse{0%,100%{transform:scale(1)}50%{transform:scale(1.18)}}
.block-container{padding-top:1.4rem}
.hero{background:linear-gradient(120deg,#4f46e5,#9333ea,#ec4899,#4f46e5);background-size:300% 300%;
 animation:gradientMove 8s ease infinite;color:#fff;padding:1.3rem 1.6rem;border-radius:16px;margin-bottom:1rem}
.hero h1{margin:0;font-size:2rem;color:#fff;padding:0}
.hero p{margin:.3rem 0 0;opacity:.92}
[data-testid="stMetric"]{animation:fadeUp .6s ease both;background:rgba(120,120,160,.09);border-radius:12px;padding:.6rem .9rem}
[data-testid="stExpander"],[data-testid="stAlert"],.stPlotlyChart{animation:fadeUp .5s ease both}
.stButton>button{transition:all .2s ease;border-radius:10px}
.stButton>button:hover{transform:translateY(-2px) scale(1.02);box-shadow:0 6px 16px rgba(79,70,229,.28)}
mark{background:#fff3a3;color:#000;padding:0 2px;border-radius:3px}
.badge{display:inline-block;padding:2px 10px;border-radius:12px;font-size:.8rem;margin-right:6px;background:#eef2ff;color:#3730a3}
.qcard{animation:slideIn .45s ease both;padding:1rem 1.2rem;border-radius:14px;background:rgba(79,70,229,.09);
 border-left:6px solid #4f46e5;font-size:1.35rem;font-weight:600;margin:.5rem 0 1rem}
.opt{padding:.85rem 1rem;border-radius:12px;margin:.4rem 0;border:2px solid rgba(120,120,160,.28);animation:fadeUp .4s ease both}
.opt.right{background:rgba(34,197,94,.2);border-color:#22c55e;animation:pop .5s ease both}
.opt.wrong{background:rgba(239,68,68,.16);border-color:#ef4444;animation:shake .5s ease both}
.opt.dim{opacity:.5}
.banner{animation:pop .6s ease both;padding:1rem 1.2rem;border-radius:14px;font-size:1.2rem;font-weight:700;margin:.6rem 0}
.banner.ok{background:rgba(34,197,94,.18);color:#15803d}
.banner.bad{background:rgba(239,68,68,.14);color:#b91c1c}
.xpbadge{display:inline-block;margin-left:10px;padding:2px 12px;border-radius:20px;background:#16a34a;color:#fff;animation:pop .7s ease both}
.quick{border-radius:14px;padding:1rem 1.2rem;margin:.6rem 0;animation:pop .5s ease both;
 background:linear-gradient(120deg,rgba(79,70,229,.13),rgba(236,72,153,.13));border:1px solid rgba(79,70,229,.35)}
.flame{display:inline-block;animation:pulse 1.2s infinite}
</style>""", unsafe_allow_html=True)

ATT, FB = "attempts.csv", "feedback.csv"
PRAISE = ["Brilliant! 🌟", "Nailed it! 🎯", "You're on fire! 🔥", "Spot on! ✨", "Great job! 👏", "Genius move! 🧠"]
ENCOURAGE = ["Not quite, but you're learning! 💪", "Close one. Check the passage below 📖", "Every miss teaches something 🌱"]

# ---------- loading ----------
@st.cache_resource
def load():
    A = joblib.load("artifacts.joblib")
    df = pd.read_pickle("df.pkl"); passages = pd.read_pickle("passages.pkl")
    M = json.load(open("metrics.json"))
    if "difficulty" not in df: df["difficulty"] = "Medium"
    df["difficulty"] = df["difficulty"].astype(str)
    return A, df, passages, M
A, df, passages, M = load()

@st.cache_data
def eda():
    ql = df.question.str.split().str.len()
    pl = df[df.support != ""].support.str.split().str.len()
    d = ["distractor1", "distractor2", "distractor3"]
    al = pd.DataFrame({"type": ["Correct"] * len(df) + ["Distractor"] * (3 * len(df)),
                       "words": pd.concat([df.correct_answer] + [df[c] for c in d]).str.split().str.len().values})
    cv = CountVectorizer(stop_words="english", max_features=25)
    cnt = cv.fit_transform(df.q_clean + " " + df.s_clean).sum(0).A1
    return ql, pl, al, pd.DataFrame({"word": cv.get_feature_names_out(), "count": cnt})

@st.cache_data
def topic_terms(name):
    sub = df[df.topic_name == name]
    cv = CountVectorizer(stop_words="english", max_features=15)
    c = cv.fit_transform(sub.q_clean + " " + sub.s_clean).sum(0).A1
    return pd.DataFrame({"word": cv.get_feature_names_out(), "count": c})

# ---------- helpers ----------
def hero(title, sub):
    st.markdown(f"<div class='hero'><h1>{title}</h1><p>{sub}</p></div>", unsafe_allow_html=True)

def ai_probs(X):
    # version-proof: compute logistic probability straight from the weights
    clf = A["clf"]
    z = np.asarray(X.dot(clf.coef_.ravel())).ravel() + float(clf.intercept_[0])
    return 1 / (1 + np.exp(-z))

def highlight(text, q):
    words = [w for w in set(re.findall(r"[a-z0-9]+", q.lower())) if len(w) > 3 and w not in ENGLISH_STOP_WORDS]
    safe = ihtml.escape(text)
    if words:
        pat = r"(?i)\b(?:" + "|".join(sorted(map(re.escape, words), key=len, reverse=True)) + r")\w*"
        safe = re.sub(pat, lambda m: f"<mark>{m.group(0)}</mark>", safe)
    return f"<div style='line-height:1.6'>{safe}</div>"

def make_hint(r):
    if not r.support: return "No passage available for this question."
    sents = re.split(r"(?<=[.!?])\s+", r.support)
    for s in sents:
        if r.correct_answer.lower() in s.lower():
            return re.sub(re.escape(r.correct_answer), "_____", s, flags=re.I)
    return sents[0][:200]

def typewriter(text, delay=0.035):
    for w in text.split(" "):
        yield w + " "
        time.sleep(delay)

def load_att():
    if os.path.exists(ATT): return pd.read_csv(ATT)
    return pd.DataFrame(columns=["time", "qid", "topic", "difficulty", "mode", "correct", "hint", "xp"])

def log_attempt(row):
    pd.DataFrame([row]).to_csv(ATT, mode="a", header=not os.path.exists(ATT), index=False)

def save_fb(q, rank, val):
    pd.DataFrame([{"time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "query": q, "rank": rank, "helpful": val}]).to_csv(
        FB, mode="a", header=not os.path.exists(FB), index=False)

def stats(att):
    xp = int(att.xp.sum()) if len(att) else 0
    streak = 0
    for c in att.correct.values[::-1]:
        if c == 1: streak += 1
        else: break
    best = cur = 0
    for c in att.correct.values:
        cur = cur + 1 if c == 1 else 0
        best = max(best, cur)
    return dict(xp=xp, level=xp // 100 + 1, streak=streak, best=best,
                acc=float(att.correct.mean()) if len(att) else 0.0, n=len(att))

def badges(att, s):
    b = []
    if s["best"] >= 3: b.append("🔥 3-in-a-row")
    if s["best"] >= 7: b.append("⚡ 7-in-a-row")
    if (att.correct == 1).sum() >= 10: b.append("🧠 10 correct")
    if s["n"] >= 10 and s["acc"] >= 0.8: b.append("🎓 80% scholar")
    if ((att.difficulty == "Hard") & (att.correct == 1)).any(): b.append("🧗 Hard solver")
    return b

def weak_topic(att, min_n=2):
    if not len(att): return None
    g = att.groupby("topic").correct.agg(["mean", "count"])
    g = g[g["count"] >= min_n]
    return g["mean"].idxmin() if len(g) else None

def setq(t): st.session_state.q = t

def quick_answer(q, passage):
    sents = [s for s in re.split(r"(?<=[.!?])\s+", passage) if len(s) > 25]
    if not sents: return None
    sims = cosine_similarity(A["rvec"].transform([q]), A["rvec"].transform(sents)).ravel()
    return sents[int(sims.argmax())]

# ---------- sidebar ----------
st.sidebar.title("🎓 AI Tutor")
page = st.sidebar.radio("Navigate", ["🏠 Resources", "🔎 Ask the Tutor", "🗂️ Topic Analysis", "🎯 Quiz", "📈 Performance"])
st.sidebar.divider()
side_stats = st.sidebar.container()

# =====================================================
if page.startswith("🏠"):
    hero("🎓 AI Tutor", "Ask doubts, get answers straight from your course material, then test yourself.")
    c = st.columns(4)
    c[0].metric("Questions", f"{len(df):,}")
    c[1].metric("Study passages", f"{len(passages):,}")
    c[2].metric("Topics", df.topic.nunique())
    c[3].metric("Avg passage", f"{int(passages.support.str.split().str.len().mean())} words")

    if st.button("💡 Show me a fun fact") or "fact" not in st.session_state:
        p = passages.sample(1).iloc[0]
        ss = [s for s in re.split(r"(?<=[.!?])\s+", p.support) if 50 < len(s) < 220]
        st.session_state.fact = random.choice(ss) if ss else p.support[:200]
    st.markdown(f"<div class='quick'>💡 <b>Did you know?</b> {ihtml.escape(st.session_state.fact)}</div>", unsafe_allow_html=True)

    t1, t2, t3, t4 = st.tabs(["📚 Browse resources", "🧹 Preprocessing demo", "📊 Data insights", "ℹ️ About"])
    with t1:
        f1, f2, f3 = st.columns([2, 1, 1])
        kw = f1.text_input("Search questions and passages", placeholder="e.g. photosynthesis")
        tp = f2.selectbox("Topic", ["All"] + sorted(df.topic_name.unique()))
        sp = f3.selectbox("Split", ["All", "train", "validation", "test"])
        v = df
        if tp != "All": v = v[v.topic_name == tp]
        if sp != "All": v = v[v.split == sp]
        if kw:
            v = v[v.question.str.contains(kw, case=False, regex=False) | v.support.str.contains(kw, case=False, regex=False)]
        st.write(f"**{len(v):,}** matching questions (showing first 200)")
        st.dataframe(v[["question", "correct_answer", "topic_name", "difficulty", "split"]].head(200), hide_index=True)
    with t2:
        st.write("How raw text becomes model-ready text.")
        if st.button("🎲 Show a random example"): st.session_state.pp = int(np.random.randint(len(df)))
        r = df.iloc[st.session_state.get("pp", 0)]
        a, b = st.columns(2)
        a.markdown("**Original question**"); a.info(r.question)
        b.markdown("**After preprocessing**"); b.success(r.q_clean)
        if r.support:
            a.markdown("**Original passage**"); a.info(r.support)
            b.markdown("**After preprocessing**"); b.success(r.s_clean)
        st.caption("Pipeline: lowercase → strip punctuation → remove stop-words → TF-IDF vectors")
    with t3:
        ql, pl, al, kwd = eda()
        a, b = st.columns(2)
        a.plotly_chart(px.histogram(x=ql, nbins=40, title="Question length (words)", labels={"x": "words"}), key="h1")
        b.plotly_chart(px.histogram(x=pl, nbins=40, title="Passage length (words)", labels={"x": "words"}), key="h2")
        a, b = st.columns(2)
        a.plotly_chart(px.box(al[al.words <= 15], x="type", y="words", title="Correct vs distractor length"), key="bx")
        b.plotly_chart(px.bar(kwd.sort_values("count"), x="count", y="word", orientation="h", title="Top 25 keywords"), key="kw")
        ms = df.assign(has=df.support != "").groupby("split").has.mean().mul(100).reset_index()
        st.plotly_chart(px.bar(ms, x="split", y="has", title="Questions with a supporting passage (%)", labels={"has": "%"}), key="ms")
    with t4:
        st.markdown("""
**What this tutor does**
- 🔎 **Ask the Tutor**: finds the best passages with TF-IDF + cosine similarity and pulls out a quick answer.
- 🎯 **Quiz**: one-click answers, hints, XP, levels, streaks and badges.
- 🤖 **AI second opinion**: a Logistic Regression model predicts the right option and shows its confidence.
- 📈 **Performance**: model metrics and your own learning progress.

Dataset: SciQ (Welbl et al., 2017). No large language model is used.""")

# =====================================================
elif page.startswith("🔎"):
    hero("🔎 Ask the Tutor", "Answers come only from the study material, with matching words highlighted.")
    ex = ["What is the process by which plants make food using sunlight?",
          "What organelle produces energy for the cell?",
          "Why do objects fall toward the earth?",
          "What is the chemical formula for table salt?"]
    cols = st.columns(len(ex))
    for i, (c, e) in enumerate(zip(cols, ex)):
        c.button(e, on_click=setq, args=(e,), key=f"ex{i}", use_container_width=True)
    q = st.text_input("Your question or doubt", key="q", placeholder="Type here...")
    k = st.slider("How many passages?", 1, 5, 3)

    if q.strip():
        with st.spinner("🔍 Searching the study material..."):
            t0 = time.perf_counter()
            s = cosine_similarity(A["rvec"].transform([q]), A["P"]).ravel()
            idx = s.argsort()[::-1][:k]
            ms = (time.perf_counter() - t0) * 1000
        st.session_state.setdefault("history", [])
        if st.session_state.get("last_q") != q:
            st.session_state.history.append(q); st.session_state.last_q = q
        st.caption(f"Searched {len(passages):,} passages in {ms:.0f} ms")
        if s[idx[0]] < 0.05:
            st.warning("No strong match in the study material. Try rephrasing with key terms.")
        else:
            qa = quick_answer(q, passages.iloc[idx[0]].support)
            if qa: st.markdown(f"<div class='quick'>⚡ <b>Quick answer:</b> {ihtml.escape(qa)}</div>", unsafe_allow_html=True)
        left, right = st.columns([3, 1])
        with left:
            for rank, i in enumerate(idx, 1):
                p = passages.iloc[i]
                with st.container(border=True):
                    st.markdown(f"**#{rank}** &nbsp; <span class='badge'>{p.topic_name}</span>", unsafe_allow_html=True)
                    st.progress(float(min(1.0, s[i])), text=f"Similarity {s[i]:.3f}")
                    st.markdown(highlight(p.support, q), unsafe_allow_html=True)
                    rel = df[df.support == p.support]
                    if len(rel):
                        with st.expander(f"📝 Check yourself ({len(rel)} question(s) from this passage)"):
                            r = rel.iloc[0]
                            o = [r.correct_answer, r.distractor1, r.distractor2, r.distractor3]
                            random.Random(int(r.qid)).shuffle(o)
                            st.write(r.question)
                            ch = st.radio("Pick one", o, index=None, key=f"cy{rank}_{r.qid}")
                            if ch is not None:
                                if ch == r.correct_answer: st.success("Correct! 🎉")
                                else: st.error("Not quite. Re-read the passage above.")
                    f1, f2, _ = st.columns([1, 1, 4])
                    if f1.button("👍 Helpful", key=f"up{rank}"):
                        save_fb(q, rank, 1); st.toast("Thanks for the feedback!", icon="👍")
                    if f2.button("👎 Not helpful", key=f"dn{rank}"):
                        save_fb(q, rank, 0); st.toast("Noted, thanks!", icon="📝")
        with right:
            fig = px.bar(x=[f"#{r}" for r in range(1, len(idx) + 1)], y=s[idx],
                         labels={"x": "Passage", "y": "Cosine similarity"}, title="Match strength")
            st.plotly_chart(fig, key="sim")
            st.markdown("**Recent searches**")
            for h in st.session_state.history[-5:][::-1]:
                st.caption("• " + h)

# =====================================================
elif page.startswith("🗂️"):
    hero("🗂️ Topic Analysis", "See how the material is organised and where the hard questions live.")
    tc = df.topic_name.value_counts().reset_index(); tc.columns = ["topic", "questions"]
    a, b = st.columns(2)
    a.plotly_chart(px.pie(tc, names="topic", values="questions", hole=.4, title="Share of questions by topic"), key="pie")
    sp = df.groupby(["topic_name", "split"]).size().reset_index(name="n")
    b.plotly_chart(px.bar(sp, x="topic_name", y="n", color="split", title="Topics across data splits"), key="spl")
    st.subheader("Difficulty by topic (AI-estimated)")
    dt = df.groupby(["topic_name", "difficulty"]).size().reset_index(name="n")
    st.plotly_chart(px.bar(dt, x="topic_name", y="n", color="difficulty", barmode="group",
                           category_orders={"difficulty": ["Easy", "Medium", "Hard"]}), key="dif")
    st.subheader("Key terms per topic")
    pick = st.selectbox("Choose a topic", sorted(df.topic_name.unique()))
    tt = topic_terms(pick)
    st.plotly_chart(px.bar(tt.sort_values("count"), x="count", y="word", orientation="h"), key="tt")
    st.dataframe(df[df.topic_name == pick][["question", "correct_answer", "difficulty"]].sample(8, random_state=0), hide_index=True)

# =====================================================
elif page.startswith("🎯"):
    hero("🎯 Practice Quiz", "Pick a mode, answer with one click, earn XP and level up.")
    z = st.session_state.setdefault("quiz", {"active": False})
    if z.get("toast"):
        st.toast(z.pop("toast"), icon="🎉")

    # ---------- setup screen ----------
    if not z["active"]:
        att_now = load_att(); wk = weak_topic(att_now)
        c1, c2, c3, c4 = st.columns(4)
        mode = c1.selectbox("Mode", ["Pick a topic", "Mixed", "Focus on my weak area"])
        topic = c2.selectbox("Topic", sorted(df.topic_name.unique()), disabled=(mode != "Pick a topic"))
        diff = c3.selectbox("Difficulty", ["Any", "Easy", "Medium", "Hard"])
        n = c4.select_slider("Questions", [5, 10, 15], value=5)
        if mode == "Focus on my weak area":
            if wk: st.info(f"Your weakest topic so far: **{wk}**")
            else: st.info("Answer a few questions first. Until then this mixes all topics.")
        if st.button("🚀 Start quiz", type="primary"):
            pool = df
            if mode == "Pick a topic": pool = pool[pool.topic_name == topic]
            elif mode.startswith("Focus") and wk: pool = pool[pool.topic_name == wk]
            if diff != "Any": pool = pool[pool.difficulty == diff]
            n = min(n, len(pool))
            if n == 0:
                st.error("No questions match these filters. Try another difficulty.")
            else:
                with st.spinner("Picking the best questions for you..."):
                    time.sleep(0.7)
                st.session_state.quiz = dict(active=True, queue=pool.sample(n).qid.tolist(), pos=0, answered=False,
                                             hint=False, hint_new=False, results=[], mode=mode, xp=0)
                st.rerun()

    else:
        i = z["pos"]; total = len(z["queue"])

        # ---------- results screen ----------
        if i >= total:
            res = z["results"]
            if not res:
                st.info("You skipped every question. Start a new round!")
            else:
                ok = sum(r["correct"] for r in res)
                st.header("🏁 Round complete")
                a, b, c = st.columns(3)
                a.metric("Score", f"{ok}/{len(res)}"); b.metric("Accuracy", f"{ok / len(res):.0%}"); c.metric("XP earned", z["xp"])
                st.markdown("### " + " ".join("✅" if r["correct"] else "❌" for r in res))
                if ok / len(res) >= 0.8: st.balloons()
                if ok / len(res) < 0.6: st.warning("Review the passages for the questions you missed, then try again.")
                missed = [r for r in res if not r["correct"]]
                if missed:
                    st.subheader("Review your mistakes")
                    for r in missed:
                        qq = df.loc[r["qid"]]
                        with st.expander(qq.question):
                            st.write(f"You chose: **{r['chosen']}** | Correct: **{qq.correct_answer}**")
                            if qq.support: st.markdown(highlight(qq.support, qq.correct_answer), unsafe_allow_html=True)
            if st.button("🔁 New round", type="primary"):
                st.session_state.quiz = {"active": False}; st.rerun()

        # ---------- question screen ----------
        else:
            row = df.loc[z["queue"][i]]
            opts = [row.correct_answer, row.distractor1, row.distractor2, row.distractor3]
            random.Random(int(row.qid)).shuffle(opts)

            run = 0
            for r in z["results"][::-1]:
                if r["correct"]: run += 1
                else: break
            flame = f" &nbsp; <span class='flame'>🔥</span> <b>{run} in a row</b>" if run >= 2 else ""
            st.progress(i / total, text=f"Question {i + 1} of {total}")
            st.markdown(f"<span class='badge'>{row.topic_name}</span><span class='badge'>{row.difficulty}</span>{flame}",
                        unsafe_allow_html=True)
            st.markdown(f"<div class='qcard'>{ihtml.escape(row.question)}</div>", unsafe_allow_html=True)

            if not z["answered"]:
                h1, h2, h3, _ = st.columns([1, 1, 1, 3])
                if h1.button("💡 Hint", use_container_width=True):
                    z["hint"] = True; z["hint_new"] = True
                if h2.button("⏭️ Skip", use_container_width=True):
                    z["pos"] += 1; z["hint"] = False; z["hint_new"] = False; st.rerun()
                if h3.button("❌ End", use_container_width=True):
                    st.session_state.quiz = {"active": False}; st.rerun()

                if z["hint"]:
                    with st.container(border=True):
                        txt = "💡 Hint: " + make_hint(row) + "  (hint halves your XP)"
                        if z["hint_new"] and hasattr(st, "write_stream"):
                            st.write_stream(typewriter(txt)); z["hint_new"] = False
                        else:
                            st.write(txt)

                st.write("**Tap your answer:**")
                cols = st.columns(2); clicked = None
                for j, o in enumerate(opts):
                    if cols[j % 2].button(o, key=f"opt{i}_{j}", use_container_width=True):
                        clicked = o
                if clicked is not None:
                    ok = clicked == row.correct_answer
                    base = {"Easy": 10, "Medium": 15, "Hard": 20}.get(row.difficulty, 10)
                    xp = (base // 2 if z["hint"] else base) if ok else 0
                    lvl_before = stats(load_att())["level"]
                    log_attempt({"time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "qid": int(row.qid),
                                 "topic": row.topic_name, "difficulty": row.difficulty, "mode": z["mode"],
                                 "correct": int(ok), "hint": int(z["hint"]), "xp": xp})
                    lvl_after = stats(load_att())["level"]
                    if lvl_after > lvl_before: z["toast"] = f"LEVEL UP! You're now level {lvl_after} 🚀"
                    z["results"].append({"qid": int(row.qid), "correct": int(ok), "chosen": clicked})
                    z["xp"] += xp
                    z.update(answered=True, chosen=clicked, last_ok=ok, last_xp=xp)
                    st.rerun()

            else:
                for o in opts:
                    if o == row.correct_answer: cls, icon = "right", "✅"
                    elif o == z["chosen"]: cls, icon = "wrong", "❌"
                    else: cls, icon = "dim", "▫️"
                    st.markdown(f"<div class='opt {cls}'>{icon} &nbsp; {ihtml.escape(str(o))}</div>", unsafe_allow_html=True)

                if z["last_ok"]:
                    st.markdown(f"<div class='banner ok'>{random.choice(PRAISE)}<span class='xpbadge'>+{z['last_xp']} XP</span></div>",
                                unsafe_allow_html=True)
                else:
                    st.markdown(f"<div class='banner bad'>{random.choice(ENCOURAGE)}</div>", unsafe_allow_html=True)

                try:
                    X = option_features(A["sim_vec"], A["opt_vec"], [row.question] * 4, opts, [row.support] * 4)
                    p = ai_probs(X); pn = p / p.sum()
                    ai = opts[int(p.argmax())]
                    verdict = "got it right ✅" if ai == row.correct_answer else "got it wrong ❌"
                    st.caption(f"🤖 AI tutor picked **{ai}** and {verdict} (confidence {pn.max():.0%})")
                    fig = px.bar(x=pn, y=opts, orientation="h", labels={"x": "AI confidence", "y": ""})
                    fig.update_layout(height=220, margin=dict(l=0, r=0, t=10, b=0))
                    st.plotly_chart(fig, key=f"ai{i}")
                except Exception:
                    st.caption("🤖 AI opinion unavailable for this question.")

                if row.support:
                    with st.expander("📖 Read the source passage", expanded=not z["last_ok"]):
                        st.markdown(highlight(row.support, row.correct_answer + " " + row.question), unsafe_allow_html=True)

                label = "Next ➡️" if i + 1 < total else "See results 🏁"
                if st.button(label, type="primary"):
                    z["pos"] += 1; z["answered"] = False; z["hint"] = False; z["hint_new"] = False; st.rerun()

# =====================================================
else:
    hero("📈 Performance", "How good is the model, and how are you doing?")
    t1, t2, t3 = st.tabs(["🧠 Model results", "🎯 My learning progress", "💬 Retrieval feedback"])
    with t1:
        c = st.columns(4)
        c[0].metric("Top-1 retrieval", f"{M['top1']:.1%}")
        c[1].metric("Top-3 retrieval", f"{M['top3']:.1%}")
        c[2].metric("Answer accuracy", f"{M['test_q_acc']:.1%}")
        c[3].metric("Avg response time", f"{M['avg_ms']:.0f} ms")
        c = st.columns(3)
        c[0].metric("Precision", f"{M['precision']:.2f}")
        c[1].metric("Recall", f"{M['recall']:.2f}")
        c[2].metric("F1-score", f"{M['f1']:.2f}")
        a, b = st.columns(2)
        if "confusion" in M:
            fig = px.imshow(np.array(M["confusion"]), text_auto=True, color_continuous_scale="Blues",
                            x=["Pred: distractor", "Pred: correct"], y=["Actual: distractor", "Actual: correct"],
                            title="Confusion matrix (test options)")
            a.plotly_chart(fig, key="cm")
        if "nb_q_acc" in M:
            cmp = pd.DataFrame({"Model": ["Logistic Regression", "Naive Bayes"] * 2,
                                "Metric": ["Answer accuracy"] * 2 + ["F1-score"] * 2,
                                "Score": [M["test_q_acc"], M["nb_q_acc"], M["f1"], M["nb_f1"]]})
            b.plotly_chart(px.bar(cmp, x="Metric", y="Score", color="Model", barmode="group",
                                  title="Logistic Regression vs Naive Bayes"), key="cmp")
        st.plotly_chart(px.bar(x=["Top-1", "Top-3"], y=[M["top1"], M["top3"]], title="Passage retrieval hit rate",
                               labels={"x": "", "y": "Hit rate"}, range_y=[0, 1]), key="ret")
    with t2:
        att = load_att(); S = stats(att)
        if not len(att):
            st.info("No quiz attempts yet. Take a quiz and your progress will appear here.")
        else:
            c = st.columns(5)
            c[0].metric("Attempts", S["n"]); c[1].metric("Accuracy", f"{S['acc']:.0%}")
            c[2].metric("XP", S["xp"]); c[3].metric("Level", S["level"]); c[4].metric("Best streak", S["best"])
            bs = badges(att, S)
            st.write("**Badges:** " + (" · ".join(bs) if bs else "none yet, keep going!"))
            wk = weak_topic(att)
            if wk: st.warning(f"📌 Focus area: **{wk}**. Try 'Focus on my weak area' mode in the Quiz.")
            a, b = st.columns(2)
            bt = att.groupby("topic").correct.mean().mul(100).reset_index()
            fig = px.bar(bt, x="topic", y="correct", title="Score by topic (%)", labels={"correct": "%"}, range_y=[0, 100])
            fig.add_hline(y=80, line_dash="dash")
            a.plotly_chart(fig, key="bt")
            bd = att.groupby("difficulty").correct.mean().mul(100).reset_index()
            b.plotly_chart(px.bar(bd, x="difficulty", y="correct", title="Score by difficulty (%)",
                                  labels={"correct": "%"}, range_y=[0, 100]), key="bd")
            att["attempt"] = range(1, len(att) + 1)
            att["running_accuracy"] = att.correct.expanding().mean() * 100
            st.plotly_chart(px.line(att, x="attempt", y="running_accuracy", title="Running accuracy (%)", range_y=[0, 100]), key="ln")
            rec = att.tail(10).merge(df[["qid", "question"]], on="qid", how="left")
            st.subheader("Recent attempts")
            st.dataframe(rec[["time", "question", "topic", "difficulty", "correct", "hint"]], hide_index=True)
            st.download_button("⬇️ Download my scores (CSV)", att.drop(columns=["attempt", "running_accuracy"]).to_csv(index=False), "my_scores.csv")
            if st.checkbox("I want to reset my progress"):
                if st.button("🗑️ Reset now"):
                    os.remove(ATT); st.rerun()
    with t3:
        if os.path.exists(FB):
            fb = pd.read_csv(FB)
            st.metric("Passages marked helpful", f"{fb.helpful.mean():.0%}", help=f"{len(fb)} ratings")
            st.dataframe(fb.tail(15), hide_index=True)
        else:
            st.info("No ratings yet. Use 👍 / 👎 on the Ask the Tutor page.")

# ---------- sidebar stats ----------
att = load_att(); S = stats(att)
with side_stats:
    c1, c2 = st.columns(2)
    c1.metric("Level", S["level"]); c2.metric("Streak", S["streak"])
    if S["streak"] >= 2:
        st.markdown(f"<span class='flame'>🔥</span> <b>{S['streak']} correct in a row!</b>", unsafe_allow_html=True)
    st.progress((S["xp"] % 100) / 100, text=f"{S['xp'] % 100}/100 XP to level {S['level'] + 1}")
    bs = badges(att, S)
    if bs: st.caption(" · ".join(bs))
