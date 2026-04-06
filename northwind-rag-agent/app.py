import streamlit as st
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))

from agent.core import build_agent
from langchain_core.messages import AIMessage, ToolMessage, HumanMessage

st.set_page_config(
    page_title="Northwind Intelligence",
    page_icon="🧠",
    layout="wide"
)

st.title("🧠 Northwind Business Intelligence Agent")
st.caption("Ask business questions — powered by SQL + RAG with LangChain & Groq")

# Sidebar with example questions
with st.sidebar:
    st.header("💡 Try these questions")
    examples = [
        "Who are the top 5 customers by total order value?",
        "What is the shipping policy for international orders?",
        "What products did our top customer order, and what is the return policy on them?",
        "Which product category generates the most revenue?",
        "What are the shipping options and how long does delivery take?",
    ]
    for q in examples:
        if st.button(q, use_container_width=True):
            st.session_state.pending_question = q

    st.divider()
    st.markdown("**Stack**")
    st.markdown("- 🦜 LangChain 1.2")
    st.markdown("- ⚡ Groq (llama-3.3-70b)")
    st.markdown("- 🗄️ SQLite + Northwind DB")
    st.markdown("- 🔍 FAISS + sentence-transformers")

# Init session state
if "messages" not in st.session_state:
    st.session_state.messages = []
if "agent" not in st.session_state:
    with st.spinner("Loading agent..."):
        st.session_state.agent = build_agent()
if "pending_question" not in st.session_state:
    st.session_state.pending_question = None

# Render chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and "reasoning" in msg:
            with st.expander("🔍 Agent reasoning", expanded=False):
                for step in msg["reasoning"]:
                    st.markdown(step)

# Handle input — either from sidebar button or chat input
user_input = st.chat_input("Ask a business question...")

if st.session_state.pending_question:
    user_input = st.session_state.pending_question
    st.session_state.pending_question = None

if user_input:
    # Show user message
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    # Run agent
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            inputs = {"messages": [{"role": "user", "content": user_input}]}
            result = st.session_state.agent.invoke(inputs)

        # Extract final answer
        final_answer = result["messages"][-1].content
        st.markdown(final_answer)

        # Extract reasoning steps
        reasoning_steps = []
        for msg in result["messages"]:
            if isinstance(msg, AIMessage) and msg.tool_calls:
                for tc in msg.tool_calls:
                    reasoning_steps.append(f"🔧 **Called tool:** `{tc['name']}`\n\n**Input:** {tc['args']}")
            elif isinstance(msg, ToolMessage):
                preview = msg.content[:300] + "..." if len(msg.content) > 300 else msg.content
                reasoning_steps.append(f"📥 **Tool result from** `{msg.name}`:\n\n{preview}")

        if reasoning_steps:
            with st.expander("🔍 Agent reasoning", expanded=False):
                for step in reasoning_steps:
                    st.markdown(step)
                    st.divider()

        # Save to history
        st.session_state.messages.append({
            "role": "assistant",
            "content": final_answer,
            "reasoning": reasoning_steps
        })