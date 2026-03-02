"""
check_env.py — Verify your environment is set up correctly.

Run this first after setting up your .env file:
    python scripts/check_env.py

It checks:
  1. Required env vars are present
  2. Anthropic API key works (makes a tiny test call)
  3. LangSmith tracing is configured
"""

import os
import sys

# Load .env file from the project root
# python-dotenv reads key=value pairs from .env and sets them as environment variables
from dotenv import load_dotenv

load_dotenv()  # Looks for .env in current directory or parents


def check_env_var(name: str, prefix: str = "") -> bool:
    """Check if an environment variable is set and looks valid."""
    value = os.getenv(name)
    if not value or value.endswith("here"):
        print(f"  MISSING: {name} — set this in your .env file")
        return False
    # Show first few chars so you can verify it's the right key
    masked = value[:8] + "..." if len(value) > 8 else value
    print(f"  OK: {name} = {masked}")
    return True


def main():
    print("\n=== Environment Check ===\n")

    all_good = True

    # Check required env vars
    print("1. Checking environment variables...")
    all_good &= check_env_var("ANTHROPIC_API_KEY")
    all_good &= check_env_var("LANGSMITH_API_KEY")
    all_good &= check_env_var("LANGSMITH_PROJECT")

    # Check LangSmith tracing flag
    tracing = os.getenv("LANGSMITH_TRACING", "false")
    if tracing.lower() == "true":
        print(f"  OK: LANGSMITH_TRACING = {tracing}")
    else:
        print(f"  WARNING: LANGSMITH_TRACING = {tracing} (set to 'true' to enable tracing)")

    if not all_good:
        print("\n Some variables are missing. Copy .env.example to .env and fill in your keys.")
        print("   cp .env.example .env")
        sys.exit(1)

    # Test Anthropic connection
    print("\n2. Testing Anthropic connection...")
    try:
        import anthropic

        client = anthropic.Anthropic()
        response = client.messages.create(
            model="claude-haiku-4-5-20251001",
            max_tokens=10,
            messages=[{"role": "user", "content": "Say 'hello' and nothing else."}],
        )
        print(f"  OK: Claude responded: {response.content[0].text}")
    except Exception as e:
        print(f"  FAILED: Anthropic error — {e}")
        all_good = False

    # Summary
    print("\n" + "=" * 30)
    if all_good:
        print("All checks passed! You're ready to run agents.")
        print("Next step: python scripts/run_agent.py")
    else:
        print("Some checks failed. Fix the issues above and re-run this script.")

    print()


if __name__ == "__main__":
    main()
