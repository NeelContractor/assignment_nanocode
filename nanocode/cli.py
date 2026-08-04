"""Command-line entry point."""

from __future__ import annotations

from typing import Any

from .agent import get_system_prompt, prune_messages, run_agent
from .models import AgentConfig
from .tools import get_all_tools
from .ui import print_banner, print_help, styled, Style


def main() -> None:
    """Main entry point for the agent."""
    print_banner()

    plan_mode = False
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": get_system_prompt()}
    ]
    tools = get_all_tools()

    while True:
        try:
            prompt = "plan > " if plan_mode else "> "
            user_input = input(prompt).strip()

            if user_input in ("/quit", "/exit", "/q"):
                break
            if user_input == "/help":
                print_help()
                continue
            if user_input == "/reset":
                messages = [{"role": "system", "content": get_system_prompt()}]
                print("Conversation reset.")
                continue
            if user_input == "/plan":
                plan_mode = not plan_mode
                print(f"Plan mode {'on' if plan_mode else 'off'}")
                continue
            if not user_input:
                continue

            messages.append({"role": "user", "content": user_input})
            config = AgentConfig(plan_mode=plan_mode)
            run_agent(messages, tools, config=config)
            prune_messages(messages)

        except (EOFError, KeyboardInterrupt):
            print()
            break
        except Exception as e:
            print(
                styled(f"\nError: {e}", Style.RED),
                file=sys.stderr,
            )


if __name__ == "__main__":
    main()