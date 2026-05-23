"""Ingest the real IPC + IT Act PDFs into the index (replaces test fixtures)."""
from dotenv import load_dotenv
load_dotenv()

from ingestion.pipeline import ingest_pdf
from indexing.pipeline import index_act, delete_act_index, list_indexed_acts

ACTS = [
    {
        "pdf_path": "data/indian-penal-code.pdf",
        "act_name": "Indian Penal Code 1860",
        "act_short": "IPC",
        "act_year": "1860",
    },
    {
        "pdf_path": "data/it_act_2000.pdf",
        "act_name": "Information Technology Act 2000",
        "act_short": "ITA",
        "act_year": "2000",
    },
]

for act in ACTS:
    print("\n" + "=" * 70)
    print(f"INGESTING: {act['act_name']}")
    print("=" * 70)

    # Clear any stale (test-fixture) index for this act
    delete_act_index(act["act_short"], act["act_year"])

    parsed = ingest_pdf(
        pdf_path=act["pdf_path"],
        act_name=act["act_name"],
        act_short=act["act_short"],
        act_year=act["act_year"],
    )
    print(f"  Parsed sections: {len(parsed.sections)}")
    print(f"  Chapters       : {parsed.metadata.total_chapters}")
    print(f"  Pages          : {parsed.metadata.total_pages}")

    result = index_act(parsed, force_reindex=True)
    print(f"  Indexed        : {result.total_chunks} chunks → {result.collection_name}")
    print(f"  Elapsed        : {result.elapsed_seconds:.2f}s")

print("\n" + "=" * 70)
print("FINAL INDEXED ACTS")
print("=" * 70)
for a in list_indexed_acts():
    print(f"  {a}")
