"""Run the UDA Hub customer support decision engine from the terminal."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys

from agentic.database import bootstrap_all
from agentic.runtime import LiveRuntime, create_live_runtime
from agentic.schemas import TicketInput, TicketOutcome


async def run_demo() -> list[TicketOutcome]:
    runtime = await create_live_runtime()
    cases = [
        TicketInput(external_user_id="f556c0", text="I cannot log in and never receive the password reset email.", channel="chat", urgency="normal", thread_id="demo_login"),
        TicketInput(external_user_id="f556c0", text="Can you tell me whether I have a confirmed reservation and where to find the QR code?", channel="email", urgency="normal", thread_id="demo_reservation"),
        TicketInput(external_user_id="88382b", text="Please pause my subscription until I am ready to use it again.", channel="crm", urgency="normal", thread_id="demo_pause"),
        TicketInput(external_user_id="f556c0", text="My neighbour says your company should repair the elevator in my building.", channel="social", urgency="high", thread_id="demo_escalation"),
    ]
    return [await runtime.run_ticket(case, inspect_state=True) for case in cases]


async def run_one_ticket(ticket: TicketInput, inspect_state: bool = False) -> TicketOutcome:
    runtime = await create_live_runtime()
    return await runtime.run_ticket(ticket, inspect_state=inspect_state)


async def interactive_chat() -> None:
    print("UDA Hub interactive support mode. Type quit to exit.")
    runtime = await create_live_runtime()
    while True:
        external_user_id = input("CultPass customer id: ").strip()
        if external_user_id.lower() in {"quit", "exit", "q"}:
            return
        text = input("Ticket: ").strip()
        ticket = TicketInput(external_user_id=external_user_id, text=text, thread_id=f"chat_{external_user_id}")
        outcome = await runtime.run_ticket(ticket, inspect_state=True)
        print("\n" + outcome.response)
        print(f"Route: {outcome.route}; confidence: {outcome.confidence:.2f}")


def parser() -> argparse.ArgumentParser:
    command = argparse.ArgumentParser(description="UDA Hub agentic customer support decision engine")
    command.add_argument("--bootstrap", action="store_true", help="Create local CultPass and UDA Hub databases")
    command.add_argument("--demo", action="store_true", help="Run four live demonstration tickets")
    command.add_argument("--interactive", action="store_true", help="Start interactive customer support mode")
    command.add_argument("--ticket", help="Customer ticket text")
    command.add_argument("--customer", default="f556c0", help="CultPass external user id")
    command.add_argument("--channel", choices=["chat", "email", "social", "crm"], default="chat")
    command.add_argument("--urgency", choices=["low", "normal", "high", "urgent"], default="normal")
    command.add_argument("--thread", default="cli_ticket", help="LangGraph session thread id")
    command.add_argument("--inspect", action="store_true", help="Show inspectable state history summary")
    return command


def main() -> None:
    args = parser().parse_args()
    if args.bootstrap:
        print(json.dumps(bootstrap_all(reset=True), indent=2))
        return
    if (args.demo or args.interactive or args.ticket) and not os.getenv("OPENAI_API_KEY"):
        print("UDA Hub needs the Vocareum supplied OPENAI_API_KEY and OPENAI_BASE_URL for live decisions.", file=sys.stderr)
        raise SystemExit(2)
    if args.demo:
        print(json.dumps([item.model_dump() for item in asyncio.run(run_demo())], indent=2))
        return
    if args.interactive:
        asyncio.run(interactive_chat())
        return
    if args.ticket:
        ticket = TicketInput(
            external_user_id=args.customer, text=args.ticket, channel=args.channel,
            urgency=args.urgency, thread_id=args.thread,
        )
        print(json.dumps(asyncio.run(run_one_ticket(ticket, inspect_state=args.inspect)).model_dump(), indent=2))
        return
    parser().print_help()


if __name__ == "__main__":
    main()
