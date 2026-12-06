# Hosted MCP Server Setup & Authentication

SparkleForge supports running as a remote Model Context Protocol (MCP) server over HTTP / Server-Sent Events (SSE) or stdio transport, allowing external clients (such as ChatGPT, Claude, Codex, or custom MCP clients) to securely interact with SparkleForge agents, tools, and memory stores.

---

## 1. Server Entrypoint & Transport

SparkleForge provides a built-in MCP server entrypoint script and command-line options to start the server.

### Starting via CLI
To start the MCP server locally or in a hosted environment:

