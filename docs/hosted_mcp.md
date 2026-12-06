# Hosting SparkleForge MCP (Model Context Protocol) Server

SparkleForge supports running as a hosted Model Context Protocol (MCP) server over Stream/SSE or standard transports, allowing remote LLM clients (such as ChatGPT, Claude, or custom Codex integrations) to securely connect and invoke SparkleForge tools, search providers, and agents.

---

## 1. Server Entrypoint & Running the Server

The primary entrypoint script for running the MCP server is located at `scripts/run_mcp_server.sh` or via the Python module execution:


