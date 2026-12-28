"""Search your own documents, and give the search to an agent that cites its sources.

    python examples/11_knowledge_base.py

Needs OPENAI_API_KEY for the agent's answer (or change the model). Search itself runs offline here: the embedder is
HashingEmbedder, which matches words and needs no model. In an application, use a real embedding model, for example
``embedder="openai:text-embedding-3-small"`` or ``"ollama:nomic-embed-text"`` for a laptop with no internet.
"""

import tempfile
from pathlib import Path

import orqestra as oq
from orqestra.knowledge import Document, F, HashingEmbedder, KnowledgeBase, split

POLICIES = [
    Document(
        "# Refunds\n\nCustomers may return any item within 14 days of delivery for a full refund.\n\n"
        "## Damaged items\n\nA damaged item is replaced free of charge. Quote your order code, for example ORD-1001.",
        source="policies/refunds.md",
        metadata={"lang": "en"},
    ),
    Document("We deliver in Lagos within two days and to other states within six days.", source="policies/delivery.md", metadata={"lang": "en"}),
    Document("Ọjà wa wà ní Lagos. A máa ń ṣí ní agogo mẹ́jọ àárọ̀ títí di agogo mẹ́fà ìrọ̀lẹ́.", source="policies/hours-yo.md", metadata={"lang": "yo"}),
]


def main(llm: oq.LLM) -> None:
    with tempfile.TemporaryDirectory() as folder:
        kb = KnowledgeBase(
            "shop-policies",
            embedder=HashingEmbedder(),
            store=oq.knowledge.stores.SQLiteStore(Path(folder) / "knowledge.db"),  # a file; nothing to install
            split=split.by_heading(max_size=600),
        )

        added = kb.add(POLICIES)
        again = kb.add(POLICIES)  # unchanged: nothing is embedded or stored twice
        print(f"Indexed {added.documents} documents as {added.chunks} chunks; adding again changed {again.documents}.")

        for hit in kb.search("damaged item ORD-1001", k=2):  # hybrid: meaning and exact words, fused
            print(f"  {hit.rank}. {hit.source} ({hit.chunk.section})")

        print("Yoruba only:", [hit.source for hit in kb.search("Lagos", filter=F("lang") == "yo")])

        agent = oq.Agent(
            llm,
            instructions="Answer from the shop's policies only, and cite them. If they do not say, say you do not know.",
            tools=[kb.as_tool("search_policies", "The shop's refund, delivery and opening-hours policies.")],
        )
        result = agent.run("My blender arrived broken. What can I do?")

        print("Answer:", result.text.strip())
        print("Sources:", ", ".join(sorted({c.title or c.url or "" for c in result.citations})))
        kb.close()


if __name__ == "__main__":
    main(oq.LLM("openai:gpt-4o-mini"))
