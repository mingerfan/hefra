"""Arthas planning tools for hefra Stage 2, served in the shape of MCP tools.

Run from the hefra checkout, in hefra's environment:

    uv run --locked python -m arthas.plan_server list
    uv run --locked python -m arthas.plan_server call describe_target --args '{"target": "hefra:targets/2x_v100_pcie.toml"}'
    uv run --locked python -m arthas.plan_server serve     # MCP over stdio
"""

__version__ = "0.1.0"
