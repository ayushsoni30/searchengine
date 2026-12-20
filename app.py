import os
import time
from datetime import datetime

import streamlit as st
import wikipedia
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_community.utilities import ArxivAPIWrapper, WikipediaAPIWrapper
from langchain_community.tools import ArxivQueryRun, WikipediaQueryRun, DuckDuckGoSearchRun
from langchain_classic.agents import initialize_agent, AgentType
from langchain_community.callbacks.streamlit import StreamlitCallbackHandler

load_dotenv()

st.set_page_config(page_title="IntellectSearch AI", page_icon="🔎", layout="centered")

# Contact email now comes from .env instead of being hardcoded
wikipedia.set_user_agent(
    f"IntellectSearchAI/2.0 ({os.getenv('CONTACT_EMAIL', 'contact@example.com')})"
)

GREETING = "Hi, I'm IntellectSearch AI. I can search the web, Wikipedia and Arxiv. What would you like to know?"
MODELS = {
    "Llama 3.3 70B (best quality)": "llama-3.3-70b-versatile",
    "Llama 3.1 8B (fastest)": "llama-3.1-8b-instant",
}
SUGGESTIONS = [
    ("🧬", "Science & Research", "Explain the paper 'Attention Is All You Need' and its impact."),
    ("💻", "Technology & News", "What are the latest updates about upcoming space missions?"),
    ("📚", "General Knowledge", "Who founded Microsoft and when did they release Windows 95?"),
]
TOOL_LABELS = {"Search": "🌐 Web", "wikipedia": "📖 Wikipedia", "arxiv": "🧪 Arxiv"}

# ---------------------------------------------------------------- styling
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700;800&display=swap');
html, body, [class*="css"], .stApp { font-family: 'Outfit', sans-serif; }
.main .block-container { max-width: 820px; padding-top: 1.5rem; padding-bottom: 6rem; }

.hero { text-align:center; padding: 1.2rem 0 1.6rem; }
.hero h1 { font-size: 2.7rem; font-weight: 800; margin: 0;
  background: linear-gradient(135deg,#60a5fa 0%,#a78bfa 100%);
  -webkit-background-clip:text; -webkit-text-fill-color:transparent; }
.hero p { color:#94a3b8; max-width:600px; margin:.6rem auto 0; line-height:1.6; }
.pill-row { display:flex; justify-content:center; gap:.5rem; margin-top:1rem; flex-wrap:wrap; }
.pill { font-size:.75rem; padding:.25rem .7rem; border-radius:999px;
  border:1px solid rgba(96,165,250,.3); color:#93c5fd; background:rgba(96,165,250,.07); }

[data-testid="stChatMessage"] { border-radius:14px; padding:1.1rem !important;
  border:1px solid rgba(255,255,255,.05); background:rgba(30,41,59,.25);
  margin-bottom:.9rem; box-shadow:0 4px 8px -2px rgba(0,0,0,.15); }
[data-testid="stChatInput"] textarea { border-radius:12px !important; }
[data-testid="stExpander"] { border-radius:10px; border:1px solid rgba(255,255,255,.06); }

.src { padding:.6rem .8rem; margin:.4rem 0; border-left:3px solid #60a5fa;
  background:rgba(96,165,250,.06); border-radius:0 8px 8px 0; font-size:.85rem; }
.src b { color:#93c5fd; }
.meta { color:#64748b; font-size:.75rem; margin-top:.4rem; }

.stButton > button { border-radius:12px; text-align:left; height:100%;
  border:1px solid rgba(255,255,255,.08); transition:all .2s; }
.stButton > button:hover { border-color:#60a5fa; transform:translateY(-2px); }
</style>
""",
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------- backend
@st.cache_resource
def load_tools(top_k: int, max_chars: int):
    wiki = WikipediaQueryRun(
        api_wrapper=WikipediaAPIWrapper(top_k_results=top_k, doc_content_chars_max=max_chars)
    )
    arxiv = ArxivQueryRun(
        api_wrapper=ArxivAPIWrapper(top_k_results=top_k, doc_content_chars_max=max_chars)
    )
    search = DuckDuckGoSearchRun(name="Search")
    return {"Search": search, "wikipedia": wiki, "arxiv": arxiv}


def build_history(messages, limit=6, max_chars=600):
    """Give the agent recent context so follow-up questions work."""
    recent = [m for m in messages[:-1] if m["content"] != GREETING][-limit:]
    return "\n".join(f"{m['role'].title()}: {m['content'][:max_chars]}" for m in recent)


def friendly_error(exc: Exception) -> str:
    text = str(exc).lower()
    if "401" in text or "invalid_api_key" in text or "invalid api key" in text:
        return "Your Groq API key looks invalid. Please check it in the sidebar."
    if "429" in text or "rate limit" in text:
        return "Rate limit reached. Wait a moment or switch to the faster model in the sidebar."
    if "timeout" in text or "connection" in text:
        return "Network problem while reaching a search provider. Please try again."
    return f"Something went wrong: {exc}"


def run_agent(prompt, api_key, model, temperature, tools, max_steps, history, callback):
    llm = ChatGroq(groq_api_key=api_key, model=model, temperature=temperature, streaming=True)
    agent = initialize_agent(
        tools,
        llm,
        agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
        handle_parsing_errors=True,
        max_iterations=max_steps,
        early_stopping_method="generate",
        return_intermediate_steps=True,
    )
    question = f"Conversation so far:\n{history}\n\nNew question: {prompt}" if history else prompt
    return agent.invoke({"input": question}, {"callbacks": [callback]})


def extract_sources(steps):
    out = []
    for action, observation in steps or []:
        out.append(
            {
                "tool": action.tool,
                "query": str(action.tool_input),
                "result": str(observation)[:500],
            }
        )
    return out


def to_markdown(messages):
    lines = [f"# IntellectSearch AI chat ({datetime.now():%Y-%m-%d %H:%M})\n"]
    for m in messages:
        lines.append(f"**{m['role'].title()}:** {m['content']}\n")
    return "\n".join(lines)


# ---------------------------------------------------------------- state
ss = st.session_state
ss.setdefault("messages", [{"role": "assistant", "content": GREETING}])
ss.setdefault("latencies", [])


def reset_chat():
    ss.messages = [{"role": "assistant", "content": GREETING}]
    ss.latencies = []


def pick_suggestion(text):
    ss.pending_prompt = text


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown("## ⚙️ Settings")
    api_key_input = st.text_input("Groq API Key", type="password", placeholder="gsk_...")
    api_key = api_key_input or os.getenv("GROQ_API_KEY")
    st.caption("🟢 Key detected" if api_key else "🔴 No key. Add one above or in a .env file")

    model_label = st.selectbox("Model", list(MODELS))
    temperature = st.slider("Creativity", 0.0, 1.0, 0.1, 0.05,
                            help="Lower is more factual. Higher is more creative.")

    st.markdown("**Sources**")
    use_web = st.toggle("🌐 Web (DuckDuckGo)", value=True)
    use_wiki = st.toggle("📖 Wikipedia", value=True)
    use_arxiv = st.toggle("🧪 Arxiv papers", value=True)

    with st.expander("Advanced"):
        top_k = st.slider("Results per source", 1, 3, 2)
        max_chars = st.slider("Characters per result", 300, 1500, 700, 100)
        max_steps = st.slider("Max reasoning steps", 2, 10, 5)

    st.divider()
    if ss.latencies:
        avg = sum(ss.latencies) / len(ss.latencies)
        c1, c2 = st.columns(2)
        c1.metric("Queries", len(ss.latencies))
        c2.metric("Avg time", f"{avg:.1f}s")

    c1, c2 = st.columns(2)
    c1.button("🗑️ Clear", on_click=reset_chat, use_container_width=True)
    c2.download_button(
        "⬇️ Export",
        to_markdown(ss.messages),
        file_name="intellectsearch_chat.md",
        use_container_width=True,
        disabled=len(ss.messages) <= 1,
    )
    st.caption("Tip: save `GROQ_API_KEY=...` in a `.env` file to skip typing it.")

# ---------------------------------------------------------------- header
st.markdown(
    """
<div class="hero">
  <h1>🔎 IntellectSearch AI</h1>
  <p>An agentic search engine powered by <b>LangChain</b> and <b>Groq</b>.
  Ask a question and watch the agent search, read and synthesize in real time.</p>
  <div class="pill-row"><span class="pill">Live web</span><span class="pill">Wikipedia</span>
  <span class="pill">Arxiv research</span><span class="pill">Cited sources</span></div>
</div>
""",
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------- input first, so UI order is correct
typed = st.chat_input("Ask anything, e.g. What is machine learning?")
prompt = typed or ss.pop("pending_prompt", None)


def render_message(msg):
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander(f"📎 Sources & tool calls ({len(msg['sources'])})"):
                for s in msg["sources"]:
                    st.markdown(
                        f"<div class='src'><b>{TOOL_LABELS.get(s['tool'], s['tool'])}</b> "
                        f"· <i>{s['query']}</i><br>{s['result']}…</div>",
                        unsafe_allow_html=True,
                    )
        if msg.get("elapsed"):
            st.markdown(f"<div class='meta'>⏱ {msg['elapsed']:.1f}s · {msg.get('model', '')}</div>",
                        unsafe_allow_html=True)


for m in ss.messages:
    render_message(m)

# Clickable suggestions on an empty chat
if len(ss.messages) <= 1 and not prompt:
    st.markdown("##### Try asking")
    cols = st.columns(len(SUGGESTIONS))
    for col, (icon, title, text) in zip(cols, SUGGESTIONS):
        col.button(f"{icon} **{title}**\n\n{text}", key=title,
                   on_click=pick_suggestion, args=(text,), use_container_width=True)

# ---------------------------------------------------------------- handle a query
if prompt:
    ss.messages.append({"role": "user", "content": prompt})
    render_message(ss.messages[-1])

    selected = [n for n, on in (("Search", use_web), ("wikipedia", use_wiki), ("arxiv", use_arxiv)) if on]

    if not api_key:
        st.info("Please add your Groq API key in the sidebar or set GROQ_API_KEY in a .env file.")
        st.stop()
    if not selected:
        st.warning("Enable at least one source in the sidebar.")
        st.stop()

    tools = load_tools(top_k, max_chars)
    active_tools = [tools[n] for n in selected]

    with st.chat_message("assistant"):
        cb = StreamlitCallbackHandler(st.container(), expand_new_thoughts=False)
        start = time.time()
        try:
            result = run_agent(
                prompt, api_key, MODELS[model_label], temperature, active_tools,
                max_steps, build_history(ss.messages), cb,
            )
            answer = result["output"]
            sources = extract_sources(result.get("intermediate_steps"))
            elapsed = time.time() - start
            ss.latencies.append(elapsed)
            ss.messages.append({
                "role": "assistant", "content": answer, "sources": sources,
                "elapsed": elapsed, "model": model_label.split(" (")[0],
            })
        except Exception as exc:
            ss.messages.append({"role": "assistant", "content": f"⚠️ {friendly_error(exc)}"})
    st.rerun()
