"""Tests for token counting in prompts."""

from unittest.mock import patch

import pytest
import tiktoken

from prompt2model.utils import api_tools


@pytest.mark.parametrize(
    "text", ["", "plain text", "a<|endoftext|>b", "λ<|fim_prefix|>"]
)
def test_count_tokens_as_ordinary_text(text):
    """Count marker spellings as text without enabling special token IDs."""
    encoding = tiktoken.get_encoding("cl100k_base")
    expected = len(encoding.encode(text, disallowed_special=()))
    assert api_tools.count_tokens_from_string(text) == expected


def test_prompt_budget_with_marker():
    """Keep the literal prompt intact and budget for all its tokens."""
    prompt = "Explain the string <|endoftext|>."
    encoding = tiktoken.get_encoding("cl100k_base")
    count = len(encoding.encode(prompt, disallowed_special=()))
    with patch.object(api_tools, "completion") as completion:
        agent = api_tools.APIAgent(max_tokens=100)
        agent.generate_one_completion(prompt, token_buffer=5)
    assert completion.call_args.kwargs["max_tokens"] == 95 - count
    assert completion.call_args.kwargs["messages"][0]["content"] == prompt
