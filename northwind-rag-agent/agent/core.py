import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain.agents import create_agent

from agent.sql_tool import get_sql_tools
from agent.rag_tool import get_rag_tool

load_dotenv()

SYSTEM_PROMPT = """You are a helpful business intelligence assistant for Northwind Traders.

You have access to two types of tools:
1. SQL tools — to query the live business database (orders, customers, products, revenue, employees)
2. business_policy_search — to look up company policies, shipping info, return rules, and product catalog details

Rules:
- For questions about numbers, transactions, or data → use SQL tools
- For questions about policies, shipping, returns, or product descriptions → use business_policy_search
- For questions that need both (e.g. top product + its return policy) → use both tools
- Always cite your sources: mention which tool provided which part of the answer
- Be concise and structured in your final answer
"""

def build_agent():
    llm = ChatGroq(
        model="llama-3.3-70b-versatile",
        temperature=0,
        api_key=os.getenv("GROQ_API_KEY")
    )

    sql_tools = get_sql_tools()
    rag_tool = get_rag_tool()
    all_tools = sql_tools + [rag_tool]

    agent = create_agent(
        model=llm,
        tools=all_tools,
        system_prompt=SYSTEM_PROMPT,
        debug=False
    )

    return agent


if __name__ == "__main__":
    agent = build_agent()

    test_questions = [
        "Who are the top 3 customers by total order value?",
        "What is the return policy for international orders?",
        "What products did our top customer order, and what is the return policy on them?"
    ]

    for q in test_questions:
        print(f"\n{'='*60}")
        print(f"Q: {q}")
        print('='*60)
        inputs = {"messages": [{"role": "user", "content": q}]}
        result = agent.invoke(inputs)
        final = result["messages"][-1].content
        print(f"\nFinal Answer:\n{final}")