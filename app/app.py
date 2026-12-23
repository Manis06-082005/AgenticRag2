"""Streamlit chat interface for the AgenticRag LangGraph agent."""

from __future__ import annotations

from pathlib import Path
import sys

from dotenv import load_dotenv
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.AgenticRag.agent.graph import build_graph
from src.AgenticRag.pipelines.ingestion_pipeline import run_ingestion

CONFIG_PATH = str(PROJECT_ROOT / "config" / "config.yaml")


st.set_page_config(
    page_title="AI Nibble Chat",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

load_dotenv(PROJECT_ROOT / ".env")


st.markdown(
    """
    <style>
    :root {
        color-scheme: dark;
        --nibble-bg: #090b0b;
        --nibble-panel: #111313;
        --nibble-sidebar: #050707;
        --nibble-line: #202424;
        --nibble-muted: #858c8c;
        --nibble-text: #f0f3f3;
        --nibble-teal: #00dfc2;
    }

    html, body, [data-testid="stAppViewContainer"], [data-testid="stMain"] {
        background: var(--nibble-bg);
        color: var(--nibble-text);
        font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    }
    [data-testid="stHeader"], [data-testid="stToolbar"], #MainMenu, footer {
        visibility: hidden;
        height: 0;
    }
    [data-testid="stSidebar"] {
        min-width: 140px;
        max-width: 140px;
        background: var(--nibble-sidebar);
        border-right: 1px solid #151919;
    }
    [data-testid="stSidebarHeader"] {
        display: none;
    }
    [data-testid="stSidebarUserContent"] {
        padding: 30px 0 12px !important;
    }
    [data-testid="stSidebar"] > div:first-child {
        padding: 18px 12px 14px;
    }
    [data-testid="stSidebar"] [data-testid="stVerticalBlock"] {
        gap: 4px;
    }
    .stApp {
        background: var(--nibble-bg);
    }
    .block-container {
        max-width: 1180px;
        padding: 0.8rem 1.2rem 1rem;
    }
    [data-testid="stSidebar"] .block-container {
        padding: 0;
    }
    .brand {
        display: flex;
        align-items: center;
        gap: 6px;
        margin: 3px 0 16px;
        color: #f2f5f5;
        font-size: 17px;
        font-weight: 650;
        letter-spacing: -0.8px;
        white-space: nowrap;
    }
    .brand-mark {
        width: 24px;
        height: 24px;
        filter: drop-shadow(0 0 7px #00dfc2aa);
    }
    .stButton > button {
        min-height: 32px;
        border: 1px solid transparent;
        border-radius: 7px;
        background: transparent;
        color: #b7bebe;
        font-size: 12px;
        text-align: left;
        transition: background 120ms ease, color 120ms ease, border-color 120ms ease;
    }
    [data-testid="stSidebar"] .stButton > button {
        justify-content: flex-start;
        padding: 0 6px;
        font-size: 11px;
        white-space: nowrap;
    }
    .stButton > button:hover {
        border-color: #263231;
        background: #171b1b;
        color: #f3f7f7;
    }
    .stButton > button[kind="primary"] {
        border-color: #202525;
        background: #1b1f1f;
        color: #f4f7f7;
    }
    .st-key-new_chat .stButton > button,
    .st-key-clear_chat .stButton > button {
        min-height: 33px;
        border: 1px solid #252a2a;
        background: #171a1a;
        color: #c9cece;
        font-size: 11px;
        text-align: center;
    }
    .st-key-suggestion_what_can_you_do .stButton > button,
    .st-key-suggestion_teach_me .stButton > button,
    .st-key-suggestion_say_hi .stButton > button {
        min-height: 34px;
        border: 1px solid #292e2e;
        background: #191c1c;
        color: #c9cece;
        font-size: 11px;
        text-align: center;
    }
    [data-testid="stSidebar"] .stButton > button[kind="primary"] {
        box-shadow: inset 2px 0 0 var(--nibble-teal);
    }
    .sidebar-spacer {
        height: 8vh;
        min-height: 32px;
    }
    .sidebar-logout {
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin: 0 8px;
        color: #c3caca;
        font-size: 12px;
    }
    .topbar {
        height: 0;
        min-height: 0;
        padding: 0;
        border-bottom: 1px solid var(--nibble-line);
    }
    .topbar-title {
        color: #e7ebeb;
        font-size: 14px;
        font-weight: 550;
        padding-top: 6px;
    }
    .hero {
        min-height: min(35vh, 360px);
        margin-top: 40px;
        display: flex;
        flex-direction: column;
        justify-content: center;
        align-items: center;
        text-align: center;
        padding: 0 12px;
    }
    .robot {
        width: 90px;
        height: 90px;
        margin-bottom: 13px;
        filter: drop-shadow(0 0 16px #00dfc277);
    }
    .hero h1 {
        margin: 0 !important;
        padding: 0 !important;
        color: #f3f4f4;
        font-size: clamp(30px, 3.8vw, 40px);
        font-weight: 420;
        letter-spacing: -1.8px;
        line-height: 1.25;
    }
    .hero p {
        margin: 16px 0 0;
        color: #777e7e;
        font-size: 12px;
    }
    [data-testid="stChatMessage"] {
        border: 1px solid #1f2424;
        border-radius: 12px;
        background: #101313;
        padding: 16px 18px;
        margin-bottom: 12px;
    }
    [data-testid="stChatInput"] {
        border: 1px solid #282e2e;
        border-radius: 12px;
        background: #101313;
    }
    [data-testid="stBottomBlockContainer"] {
        padding: 0.4rem 1.25rem !important;
        background: var(--nibble-bg);
    }
    [data-testid="stChatInput"] textarea {
        color: #eef1f1;
    }
    .sources {
        margin-top: 10px;
        color: var(--nibble-muted);
        font-size: 12px;
    }
    .page-placeholder {
        max-width: 620px;
        margin: 20vh auto 0;
        text-align: center;
        color: var(--nibble-muted);
    }
    .page-placeholder h2 {
        color: var(--nibble-text);
        font-size: 28px;
        font-weight: 500;
    }
    @media (max-width: 760px) {
        [data-testid="stSidebar"] {
            min-width: 140px;
            max-width: 140px;
        }
        [data-testid="stSidebar"] > div:first-child {
            padding-left: 7px;
            padding-right: 7px;
        }
        .block-container {
            padding-left: 1rem;
            padding-right: 1rem;
        }
        .hero h1 {
            font-size: 32px;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


ROBOT_MARK = """
<svg class="brand-mark" viewBox="0 0 40 40" aria-hidden="true">
  <rect x="4" y="7" width="32" height="27" rx="5" fill="#00d9bd"/>
  <rect x="8" y="11" width="24" height="19" rx="3" fill="#062c2d"/>
  <circle cx="15" cy="19" r="2.4" fill="#8efff1"/>
  <circle cx="25" cy="19" r="2.4" fill="#8efff1"/>
  <path d="M15 25q5 4 10 0" fill="none" stroke="#8efff1" stroke-width="2" stroke-linecap="round"/>
</svg>
"""

ROBOT_HERO = """
<svg class="robot" viewBox="0 0 140 140" role="img" aria-label="Nibble robot">
  <path d="M70 18V8m0 0q0-5 5-5" fill="none" stroke="#00d9bd" stroke-width="3" stroke-linecap="round"/>
  <circle cx="78" cy="3" r="3" fill="#00e8cb"/>
  <rect x="16" y="30" width="108" height="87" rx="15" fill="#062b2e" stroke="#00e6c6" stroke-width="5"/>
  <rect x="25" y="39" width="90" height="68" rx="10" fill="#05d9bd"/>
  <rect x="31" y="45" width="78" height="56" rx="8" fill="#0b7775"/>
  <path d="M41 54h57v37H41z" fill="#10bfb0" opacity=".8"/>
  <ellipse cx="52" cy="70" rx="7" ry="9" fill="#072936"/>
  <ellipse cx="88" cy="70" rx="7" ry="9" fill="#072936"/>
  <circle cx="54" cy="67" r="2.5" fill="#eaffff"/>
  <circle cx="90" cy="67" r="2.5" fill="#eaffff"/>
  <path d="M56 84q14 15 28 0" fill="none" stroke="#073c42" stroke-width="4" stroke-linecap="round"/>
  <rect x="49" y="117" width="42" height="8" rx="4" fill="#087981"/>
  <rect x="55" y="126" width="30" height="5" rx="2.5" fill="#044d5c"/>
  <circle cx="112" cy="101" r="3" fill="#ffd45c"/>
  <path d="M28 117v7m84-7v7" stroke="#10ddc1" stroke-width="4" stroke-linecap="round"/>
</svg>
"""

SUGGESTIONS = (
    "💡  What can you do?",
    "🧠  Teach me something!",
    "👋  Say hi to Nibble",
)

NAV_ITEMS = (
    ("AI Chat", "◉"),
    ("Profile", "◎"),
    ("Settings", "⚙"),
    ("Saved Chats", "▣"),
    ("Tools", "◇"),
    ("Explore Nibble", "⌕"),
    ("Questions", "▢"),
    ("Moodboard", "▦"),
    ("Planner", "▤"),
)


def initialize_state() -> None:
    st.session_state.setdefault("active_page", "AI Chat")
    st.session_state.setdefault("messages", [])
    st.session_state.setdefault("saved_chats", [])
    st.session_state.setdefault("queued_prompt", "")


def start_new_chat() -> None:
    messages = st.session_state.get("messages", [])
    if messages:
        title = next(
            (item["content"] for item in messages if item["role"] == "user"),
            "New conversation",
        )
        st.session_state.saved_chats.insert(
            0,
            {"title": title[:54], "messages": list(messages)},
        )
        st.session_state.saved_chats = st.session_state.saved_chats[:20]
    st.session_state.messages = []
    st.session_state.queued_prompt = ""
    st.session_state.active_page = "AI Chat"


def clear_chat() -> None:
    st.session_state.messages = []
    st.session_state.queued_prompt = ""
    st.session_state.active_page = "AI Chat"


@st.cache_resource(show_spinner=False)
def get_agent():
    run_ingestion(CONFIG_PATH)
    return build_graph(CONFIG_PATH)


def invoke_agent(question: str) -> dict:
    agent = get_agent()
    return agent.invoke(
        {
            "question": question,
            "documents": [],
            "answer": "",
            "retries": 0,
            "context_sufficient": False,
            "web_context_sufficient": False,
        }
    )


initialize_state()

with st.sidebar:
    st.markdown(
        f'<div class="brand">{ROBOT_MARK}<span>ai Nibble</span></div>',
        unsafe_allow_html=True,
    )
    for label, icon in NAV_ITEMS:
        if st.button(
            f"{icon}  {label}",
            key=f"nav_{label.lower().replace(' ', '_')}",
            type="primary" if st.session_state.active_page == label else "secondary",
            use_container_width=True,
        ):
            st.session_state.active_page = label
            st.rerun()
    st.markdown('<div class="sidebar-spacer"></div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sidebar-logout"><span>Log out</span><span>↪</span></div>',
        unsafe_allow_html=True,
    )

active_page = st.session_state.active_page
title_col, new_col, clear_col = st.columns([4.5, 1.6, 1.6], vertical_alignment="center")
with title_col:
    st.markdown(
        f'<div class="topbar-title">{active_page if active_page != "AI Chat" else "AI Nibble Chat"}</div>',
        unsafe_allow_html=True,
    )
with new_col:
    st.button(
        "+  New chat",
        key="new_chat",
        on_click=start_new_chat,
        use_container_width=True,
    )
with clear_col:
    st.button(
        "↻  Clear chat",
        key="clear_chat",
        on_click=clear_chat,
        use_container_width=True,
    )

st.markdown('<div class="topbar"></div>', unsafe_allow_html=True)

if active_page == "AI Chat":
    if not st.session_state.messages:
        st.markdown(
            f'<section class="hero">{ROBOT_HERO}'
            '<h1>Your smart AI buddy<br>for all things digital</h1>'
            '<p>Ask, build, explore — with Nibble</p></section>',
            unsafe_allow_html=True,
        )
        suggestion_cols = st.columns([1.2, 1.35, 1.05], gap="small")
        suggestion_keys = ("what_can_you_do", "teach_me", "say_hi")
        for column, suggestion, suggestion_key in zip(
            suggestion_cols,
            SUGGESTIONS,
            suggestion_keys,
        ):
            with column:
                if st.button(
                    suggestion,
                    key=f"suggestion_{suggestion_key}",
                    use_container_width=True,
                ):
                    st.session_state.queued_prompt = suggestion.split("  ", 1)[-1]
                    st.rerun()
    else:
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
                if message.get("sources"):
                    st.markdown(
                        "**Sources**  \n"
                        + "  \n".join(f"- {source}" for source in message["sources"]),
                    )

    prompt = st.chat_input(
        "Type a thought... Nibble responds. Pixel-perfect magic.",
        key="chat_composer",
    )
    prompt = prompt or st.session_state.queued_prompt
    if prompt:
        st.session_state.queued_prompt = ""
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.spinner("Nibble is thinking..."):
            result = invoke_agent(prompt)
        answer = result.get("answer", "No answer was generated.")
        sources = [
            str(document.metadata.get("source", "Unknown"))
            for document in result.get("documents", [])
        ]
        st.session_state.messages.append(
            {"role": "assistant", "content": answer, "sources": sources}
        )
        st.rerun()
elif active_page == "Saved Chats":
    if not st.session_state.saved_chats:
        st.markdown(
            '<div class="page-placeholder"><h2>No saved chats yet</h2>'
            '<p>Start a new chat after a conversation to save it here.</p></div>',
            unsafe_allow_html=True,
        )
    else:
        for index, conversation in enumerate(st.session_state.saved_chats):
            if st.button(
                f"💬  {conversation['title']}",
                key=f"saved_chat_{index}",
                use_container_width=True,
            ):
                st.session_state.messages = list(conversation["messages"])
                st.session_state.active_page = "AI Chat"
                st.rerun()
else:
    st.markdown(
        f'<div class="page-placeholder"><h2>{active_page}</h2>'
        '<p>This section is not available in this version yet.</p></div>',
        unsafe_allow_html=True,
    )
