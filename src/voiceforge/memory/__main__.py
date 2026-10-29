import argparse
import json
import logging

from dotenv import dotenv_values

from voiceforge.memory.config import MemorySettings
from voiceforge.memory.models import CustomerIdentity
from voiceforge.memory.runtime import MemoryRuntime, project_root


class OperatorTestIdentity:
    """Local validation fixture only. This is deliberately not production auth."""

    def __init__(self):
        values = dotenv_values(project_root() / ".env")
        tenant = values.get("MEMORY_TEST_TENANT_ID") or ""
        customer = values.get("MEMORY_TEST_CUSTOMER_ID") or ""
        principals = json.loads(values.get("MEMORY_TEST_PRINCIPALS_JSON") or "[]")
        if not isinstance(principals, list) or not all(isinstance(item, str) for item in principals):
            raise ValueError("Test principal configuration must be a JSON string array")
        self.identity = CustomerIdentity(
            tenant, customer, tuple(principals), values.get("MEMORY_TEST_CONSENT") == "true",
        )

    def authenticate(self, credential: str) -> CustomerIdentity:
        if credential != "operator-test-fixture":
            raise PermissionError("Only the explicitly selected operator fixture is supported")
        return self.identity


def main() -> None:
    parser = argparse.ArgumentParser(description="Module 7 validation; no production login is provided")
    parser.add_argument("--operator-test-fixture", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("check", help="Validate configuration without opening Azure or Qdrant")
    retrieval = sub.add_parser("retrieve")
    retrieval.add_argument("--query", required=True)
    preference = sub.add_parser("preference")
    preference.add_argument("--key", choices=["preferred_language", "communication_style"], required=True)
    preference.add_argument("--value", required=True)
    preference.add_argument("--event-id", required=True)
    episode = sub.add_parser("episode")
    episode.add_argument("--text", required=True)
    episode.add_argument("--topic", required=True)
    episode.add_argument("--type", choices=[
        "previous_call", "claim_enquiry", "reported_issue", "resolution", "follow_up",
    ], required=True)
    episode.add_argument("--status", choices=["reported", "pending", "resolved", "unknown"], required=True)
    episode.add_argument("--case-reference")
    episode.add_argument("--event-id", required=True)
    delete = sub.add_parser("delete")
    delete.add_argument("--memory-id", required=True)
    delete.add_argument("--confirm-delete", action="store_true", required=True)
    erase = sub.add_parser("erase-customer")
    erase.add_argument("--confirm-delete", action="store_true", required=True)
    purge = sub.add_parser("purge-expired")
    purge.add_argument("--confirm-delete", action="store_true", required=True)
    chat = sub.add_parser("chat")
    chat.add_argument("--speak", action="store_true")
    chat.add_argument("--intent", choices=["general", "policy_question", "claim_status"], default="policy_question")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)
    settings = MemorySettings.from_env(project_root())
    if args.command == "check":
        print("Memory configuration is valid. No network or storage operations performed.")
        return
    if not args.operator_test_fixture:
        parser.error("Live commands require --operator-test-fixture; production authentication is not implemented")
    auth = OperatorTestIdentity()
    print("WARNING: using a local operator identity fixture, not production authentication.")
    credential = "operator-test-fixture"
    identity = auth.authenticate(credential)
    with MemoryRuntime(settings) as runtime:
        from datetime import datetime, timezone

        now = datetime.now(timezone.utc)
        if args.command == "retrieve":
            context = runtime.memory.retrieve(identity, args.query, now)
            print(json.dumps(context.payload(), indent=2))
            print("Estimated memory context tokens:", context.tokens)
        elif args.command == "preference":
            print(runtime.memory.remember(
                identity, event_id=args.event_id, kind="preference",
                text=f"{args.key}: {args.value}", topic=args.key, now=now,
                preference_key=args.key, preference_value=args.value,
            ))
        elif args.command == "episode":
            print(runtime.memory.remember(
                identity, event_id=args.event_id, kind="episode", text=args.text,
                topic=args.topic, now=now, episode_type=args.type, status=args.status,
                case_reference=args.case_reference,
            ))
        elif args.command == "delete":
            runtime.memory.delete(identity, args.memory_id)
            print("Scoped memory deletion verified.")
        elif args.command == "erase-customer":
            print("Scoped records deleted:", runtime.memory.delete_customer(identity))
        elif args.command == "purge-expired":
            print("Expired records deleted:", runtime.memory.purge_expired(identity, now))
        else:
            adapter = runtime.adapter(auth)
            session = adapter.open(credential)
            try:
                print("Type /finish to extract and persist this call; /cancel discards it.")
                while True:
                    utterance = input("Customer: ").strip()
                    if utterance == "/cancel":
                        break
                    if utterance == "/finish":
                        print("Persisted memory IDs:", adapter.finish(credential, session))
                        break
                    if not utterance:
                        continue
                    result = adapter.respond(
                        credential, session, utterance, args.intent, speak=args.speak,
                    )
                    print("VoiceForge:", result.text)
                    print("Memory available:", result.memory_available)
                    print("Estimated data-context tokens:", result.input_tokens)
                    print("Turn latency ms:", round(result.latency_ms, 2))
                for measurement in runtime.model.measurements:
                    print(measurement)
            finally:
                adapter.close(credential, session)


if __name__ == "__main__":
    main()
