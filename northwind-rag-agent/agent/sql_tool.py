from langchain_community.utilities import SQLDatabase
from langchain_community.agent_toolkits import SQLDatabaseToolkit
from langchain_groq import ChatGroq
from dotenv import load_dotenv
import os

load_dotenv()

DB_PATH = "data/northwind.db"

def get_sql_tools():
    db = SQLDatabase.from_uri(
        f"sqlite:///{DB_PATH}",
        include_tables=[
            "Customers",
            "Orders",
            "Order Details",
            "Products",
            "Categories",
            "Employees",
            "Shippers",
            "Suppliers"
        ],
        sample_rows_in_table_info=2
    )

    llm = ChatGroq(
        model="llama-3.3-70b-versatile",
        temperature=0,
        api_key=os.getenv("GROQ_API_KEY")
    )

    toolkit = SQLDatabaseToolkit(db=db, llm=llm)
    tools = toolkit.get_tools()

    return tools


if __name__ == "__main__":
    tools = get_sql_tools()
    print(f"SQL tools loaded: {[t.name for t in tools]}")