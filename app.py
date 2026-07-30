import streamlit as st
from langchain_groq import ChatGroq
from langchain_community.utilities import ArxivAPIWrapper,WikipediaAPIWrapper
from langchain_community.tools import ArxivQueryRun,WikipediaQueryRun,DuckDuckGoSearchRun
from langchain_classic.agents import initialize_agent,AgentType
from langchain_community.callbacks.streamlit import StreamlitCallbackHandler
import os
from dotenv import load_dotenv
import wikipedia

# Set page configuration to make it wide and set a custom title
st.set_page_config(page_title="IntellectSearch AI", page_icon="🔎", layout="centered")

# Set user agent for wikipedia package to avoid rate limiting / JSONDecodeError
wikipedia.set_user_agent("SearchEngineApp/1.0 (ayush@example.com)")

load_dotenv()

# Custom CSS for Professional Premium Styling
st.markdown("""
<style>
    /* Import modern font */
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700&display=swap');

    html, body, [class*="css"], .stApp {
        font-family: 'Outfit', sans-serif;
    }
    
    /* Main container styling */
    .main .block-container {
        max-width: 800px;
        padding-top: 2rem;
        padding-bottom: 5rem;
    }
    
    /* Chat input styling */
    [data-testid="stChatInput"] {
        padding-bottom: 1.5rem !important;
    }
    
    [data-testid="stChatInput"] input {
        border-radius: 12px !important;
        border: 1px solid rgba(255, 255, 255, 0.1) !important;
        background-color: rgba(30, 41, 59, 0.7) !important;
        color: #f1f5f9 !important;
        padding: 0.8rem 1rem !important;
    }
    
    [data-testid="stChatInput"] button {
        background-color: #60a5fa !important;
        color: white !important;
        border-radius: 8px !important;
        padding: 0.5rem !important;
    }
    
    /* Thought process containers (Streamlit Expanders) */
    .streamlit-expanderHeader {
        background-color: rgba(30, 41, 59, 0.4) !important;
        border-radius: 10px !important;
        border: 1px solid rgba(255, 255, 255, 0.05) !important;
        padding: 0.5rem 1rem !important;
        font-size: 0.9rem !important;
        color: #94a3b8 !important;
    }
    
    .streamlit-expanderContent {
        background-color: rgba(15, 23, 42, 0.2) !important;
        border-radius: 0 0 10px 10px !important;
        border: 1px solid rgba(255, 255, 255, 0.05) !important;
        border-top: none !important;
        padding: 1rem !important;
    }
    
    /* Style Chat Messages */
    [data-testid="stChatMessage"] {
        border-radius: 14px !important;
        padding: 1.2rem !important;
        border: 1px solid rgba(255, 255, 255, 0.04) !important;
        background-color: rgba(30, 41, 59, 0.25) !important;
        margin-bottom: 1rem !important;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1), 0 2px 4px -1px rgba(0, 0, 0, 0.06);
    }
</style>
""", unsafe_allow_html=True)

## Arxiv and wikipedia Tools
@st.cache_resource
def load_tools():
    arxiv_wrapper=ArxivAPIWrapper(top_k_results=1, doc_content_chars_max=400)
    arxiv=ArxivQueryRun(api_wrapper=arxiv_wrapper)

    api_wrapper=WikipediaAPIWrapper(top_k_results=1,doc_content_chars_max=400)
    wiki=WikipediaQueryRun(api_wrapper=api_wrapper)

    search=DuckDuckGoSearchRun(name="Search")
    return search, arxiv, wiki

search, arxiv, wiki = load_tools()

# Sidebar for settings
st.sidebar.markdown("""
<div style="padding-bottom: 1rem;">
    <h2 style="margin: 0; color: #f1f5f9; font-size: 1.5rem; font-weight: 700;">⚙️ Dashboard Settings</h2>
    <p style="color: #64748b; font-size: 0.85rem; margin-top: 0.2rem;">Configure credentials and verify connection status</p>
</div>
""", unsafe_allow_html=True)

# Let the user paste a key directly in the UI; falls back to .env / OS env var
api_key = st.sidebar.text_input("Groq API Key", type="password", placeholder="Enter Your Own GROQ Key Here")
active_api_key = api_key or os.getenv("GROQ_API_KEY")
api_status = "🟢 Connected" if active_api_key else "🔴 Missing API Key"

st.sidebar.markdown(f"""
<div style="background-color: rgba(30, 41, 59, 0.4); padding: 1rem; border-radius: 12px; margin-top: 1.5rem; border: 1px solid rgba(255, 255, 255, 0.05);">
    <h4 style="margin: 0 0 0.8rem 0; color: #f1f5f9; font-size: 0.95rem;">System Status</h4>
    <div style="display: flex; flex-direction: column; gap: 0.6rem; font-size: 0.85rem;">
        <div style="display: flex; justify-content: space-between;">
            <span style="color: #94a3b8;">Groq API Connection</span>
            <span style="font-weight: 600;">{api_status}</span>
        </div>
        <div style="display: flex; justify-content: space-between;">
            <span style="color: #94a3b8;">DuckDuckGo Search</span>
            <span style="font-weight: 600; color: #4ade80;">🟢 Active</span>
        </div>
        <div style="display: flex; justify-content: space-between;">
            <span style="color: #94a3b8;">Wikipedia API</span>
            <span style="font-weight: 600; color: #4ade80;">🟢 Active</span>
        </div>
        <div style="display: flex; justify-content: space-between;">
            <span style="color: #94a3b8;">Arxiv Engine</span>
            <span style="font-weight: 600; color: #4ade80;">🟢 Active</span>
        </div>
    </div>
</div>

<div style="margin-top: 2rem; padding: 0.5rem; border-radius: 8px; background-color: rgba(96, 165, 250, 0.05); border: 1px dashed rgba(96, 165, 250, 0.2);">
    <p style="margin: 0; font-size: 0.75rem; color: #93c5fd; line-height: 1.4;">
        💡 <b>Tip:</b> If you don't want to type your API key every session, save it in a <code>.env</code> file as <code>GROQ_API_KEY=your_key</code> in your workspace directory.
    </p>
</div>
""", unsafe_allow_html=True)


# Main layout header
st.markdown("""
<div style="text-align: center; padding: 1.5rem 0 2rem 0;">
    <h1 style="font-size: 2.8rem; font-weight: 800; background: linear-gradient(135deg, #60a5fa 0%, #a78bfa 100%); -webkit-background-clip: text; -webkit-text-fill-color: transparent;">
        🔎 IntellectSearch AI
    </h1>
    <p style="font-size: 1.05rem; color: #94a3b8; max-width: 600px; margin: 0.5rem auto 0 auto; line-height: 1.6;">
        An agentic search engine powered by <strong>LangChain</strong> and <strong>Groq Llama 3</strong>. Ask questions and watch the agent browse DuckDuckGo, Wikipedia, and Arxiv to synthesize answers in real-time.
    </p>
</div>
""", unsafe_allow_html=True)


if "messages" not in st.session_state:
    st.session_state["messages"]=[
        {"role":"assistant","content":"Hi, I'm a chatbot who can search the web. How can I help you?"}
    ]

# Render chat history
for msg in st.session_state.messages:
    st.chat_message(msg["role"]).write(msg['content'])

# Render suggested queries on empty chat
if len(st.session_state.messages) <= 1:
    st.markdown("""
    <div style="margin-top: 2rem; padding: 0 1rem;">
        <h3 style="color: #64748b; font-size: 0.9rem; font-weight: 600; margin-bottom: 1rem; text-align: center; text-transform: uppercase; letter-spacing: 1px;">Suggested Queries</h3>
        <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 1rem;">
            <div style="background-color: rgba(30, 41, 59, 0.35); border: 1px solid rgba(255, 255, 255, 0.05); padding: 1rem; border-radius: 12px; transition: all 0.2s;">
                <h4 style="margin: 0 0 0.5rem 0; font-size: 0.9rem; color: #f1f5f9; font-weight: 600;">🧬 Science & Research</h4>
                <p style="margin: 0; font-size: 0.8rem; color: #94a3b8; line-height: 1.4;">"Explain the paper 'Attention Is All You Need' and its impact."</p>
            </div>
            <div style="background-color: rgba(30, 41, 59, 0.35); border: 1px solid rgba(255, 255, 255, 0.05); padding: 1rem; border-radius: 12px; transition: all 0.2s;">
                <h4 style="margin: 0 0 0.5rem 0; font-size: 0.9rem; color: #f1f5f9; font-weight: 600;">💻 Technology & News</h4>
                <p style="margin: 0; font-size: 0.8rem; color: #94a3b8; line-height: 1.4;">"What are the latest updates about the upcoming space missions in 2026?"</p>
            </div>
            <div style="background-color: rgba(30, 41, 59, 0.35); border: 1px solid rgba(255, 255, 255, 0.05); padding: 1rem; border-radius: 12px; transition: all 0.2s;">
                <h4 style="margin: 0 0 0.5rem 0; font-size: 0.9rem; color: #f1f5f9; font-weight: 600;">📚 General Knowledge</h4>
                <p style="margin: 0; font-size: 0.8rem; color: #94a3b8; line-height: 1.4;">"Who founded Microsoft and when did they release Windows 95?"</p>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

# User query entry
if prompt:=st.chat_input(placeholder="What is machine learning?"):
    st.session_state.messages.append({"role":"user","content":prompt})
    st.chat_message("user").write(prompt)

    if not active_api_key:
        st.info("Please add your Groq API key in the sidebar or set it as GROQ_API_KEY in a .env file to continue.")
        st.stop()

    llm=ChatGroq(groq_api_key=active_api_key,model="llama-3.3-70b-versatile",streaming=True)
    tools=[search,arxiv,wiki]

    search_agent=initialize_agent(tools,llm,agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,handle_parsing_errors=True)

    with st.chat_message("assistant"):
        st_cb=StreamlitCallbackHandler(st.container(),expand_new_thoughts=False)
        response=search_agent.run(prompt,callbacks=[st_cb])
        st.session_state.messages.append({'role':'assistant',"content":response})
        st.write(response)