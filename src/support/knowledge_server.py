import psycopg
from mcp.server.fastmcp import FastMCP

from support import knowledge, settings

mcp = FastMCP("knowledge", port=settings.KNOWLEDGE_PORT, stateless_http=True, json_response=True)


@mcp.tool()
def search_policies(question: str) -> str:
    """Find the store policy sections that best match a question."""
    with psycopg.connect(settings.DATABASE_URL) as conn:
        return knowledge.search_policies(conn, question)


@mcp.tool()
def get_product(name: str) -> str:
    """Look up a product's price, warranty and description by its name."""
    with psycopg.connect(settings.DATABASE_URL) as conn:
        return knowledge.get_product(conn, name)


if __name__ == "__main__":
    mcp.run(transport="streamable-http")
