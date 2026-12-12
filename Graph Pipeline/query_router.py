"""
LLM Query Router
================

Uses a small, cheap LLM call to parse a natural language query into structured
intent: which function/class the user is asking about, and in which direction
the graph should be traversed.

Returns:
    {"target_nodes": ["function_name"], "direction": "backward"|"forward"|"both"}

Falls back to empty intent if the API key is missing or the call fails.
"""

import os
import json
from openai import OpenAI


class LLMQueryRouter:
    """
    Extracts structured intent from a natural language codebase query.
    """

    def __init__(self):
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            self.client = None
            self.model = "gpt-4o-mini"
            return

        base_url = os.getenv("OPENAI_BASE_URL")
        # Auto-set OpenRouter base URL if key is an OpenRouter key
        if not base_url and api_key.startswith("sk-or-"):
            base_url = "https://openrouter.ai/api/v1"

        client_opts = {"api_key": api_key}
        if base_url:
            client_opts["base_url"] = base_url

        self.client = OpenAI(**client_opts)
        # Use the same CHAT_MODEL the rest of the system uses
        self.model = os.getenv("CHAT_MODEL", "openai/gpt-4o-mini" if api_key.startswith("sk-or-") else "gpt-4o-mini")

    def extract_intent(self, query: str) -> dict:
        """
        Returns {"target_nodes": [...], "direction": "backward"|"forward"|"both"}.
        Falls back to empty values on any failure.
        """
        if not self.client:
            return {"target_nodes": [], "direction": "none"}

        system_prompt = (
            "You are a routing agent for a codebase graph RAG system.\n"
            "Given a human query, extract the specific literal function or class names they are asking about.\n"
            "Also determine the strict 'direction' of graph traversal:\n"
            "- 'backward'  (impact: what breaks, what calls X, what is affected by X)\n"
            "- 'forward'   (dependencies: what does X call, what does X depend on)\n"
            "- 'both'      (ambiguous, or general explanation)\n"
            "Return ONLY a raw valid JSON object.\n"
            'Example 1: {"target_nodes": ["authenticate_user"], "direction": "backward"}\n'
            'Example 2: {"target_nodes": ["process_data"], "direction": "both"}'
        )

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": query},
                ],
                response_format={"type": "json_object"},
                temperature=0,
                max_tokens=60,
            )
            return json.loads(response.choices[0].message.content)
        except Exception as e:
            print(f"[dim]LLM Router warning: {e}. Falling back to heuristics.[/dim]")
            return {"target_nodes": [], "direction": "none"}
