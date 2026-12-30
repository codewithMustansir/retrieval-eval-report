#!/usr/bin/env python3
#compare two retrieval methods (v0=vector search, v1=hybrid search) against the golden set of questions and expected relevant chunk IDs
import argparse, json
from collections import defaultdict
from pathlib import Path
from dotenv import load_dotenv
from src.loader import load_documents
from src.chunker import chunk_documents
from src.embedder import Embedder, load_or_create_vectors
from retrievers import vector_search, hybrid_search

ROOT = Path(__file__).resolve().parent

#function to compute recall for a single question given the golden set and retrieved chunks
def recall_for(gold, retrieved):
    relevant = set(gold["relevant_chunk_ids"])
    found = relevant.intersection(x["chunk_id"] for x in retrieved)
    return len(found) / len(relevant) if relevant else 0.0

#function to evaluate both retrieval methods against the golden set of questions and expected relevant chunk IDs
def evaluate(golden, chunks, vectors, embedder, k=5):
    records = {"v0": [], "v1": []}
    for item in golden:
        qvec = embedder.encode([item["question"]])[0]
        runs = {
            "v0": vector_search(qvec, chunks, vectors, k),
            "v1": hybrid_search(item["question"], qvec, chunks, vectors, k),
        }
        for version, retrieved in runs.items():
            score = recall_for(item, retrieved)
            got = [x["chunk_id"] for x in retrieved]
            records[version].append({"id":item["id"],"question":item["question"],
                "question_type":item["question_type"],"recall":score,
                "wanted":item["relevant_chunk_ids"],"got":got,
                "missed":sorted(set(item["relevant_chunk_ids"])-set(got))})
    return records


def print_report(records, k):
    for version in ("v0", "v1"):
        rows = records[version]
        mean = sum(x["recall"] for x in rows) / max(len(rows),1)
        print(f"\n{version}: recall@{k} = {mean:.3f} ({sum(x['recall'] for x in rows):.2f}/{len(rows)} question-recall units)")
        grouped = defaultdict(list)
        for row in rows:
            grouped[row["question_type"]].append(row["recall"])
        for typ in sorted(grouped):
            vals = grouped[typ]
            print(f"  {typ:16s} {sum(vals)/len(vals):.3f} ({len(vals)} questions)")
        misses = [x for x in rows if x["missed"]]
        print(f"  misses: {len(misses)}")
        for row in misses:
            print(f"  MISS {row['id']} [{row['question_type']}] {row['question']}")
            print(f"       wanted={row['wanted']}\n       got={row['got']}\n       missing={row['missed']}")
    v0 = sum(x["recall"] for x in records["v0"]) / len(records["v0"])
    v1 = sum(x["recall"] for x in records["v1"]) / len(records["v1"])
    print(f"\nChange: {(v1-v0)*100:+.1f} percentage points")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--chunk-size", type=int, default=800)
    parser.add_argument("--overlap", type=int, default=150)
    parser.add_argument("--output", default="eval_results.json")
    args = parser.parse_args()
    if args.k <= 0: raise SystemExit("--k must be positive")
    load_dotenv()
    golden = json.loads((ROOT/"golden.json").read_text(encoding="utf-8"))
    if len(golden) != 20: raise SystemExit(f"Expected 20 golden questions; found {len(golden)}")
    docs = load_documents(ROOT/"data")
    chunks = chunk_documents(docs, args.chunk_size, args.overlap)
    ids = {c["chunk_id"] for c in chunks}
    for item in golden:
        unknown = set(item["relevant_chunk_ids"])-ids
        if unknown: raise SystemExit(f"{item['id']} references unknown chunk IDs: {sorted(unknown)}")
    embedder = Embedder()
    vectors = load_or_create_vectors(chunks, ROOT/"vector_store", embedder)
    records = evaluate(golden, chunks, vectors, embedder, args.k)
    print_report(records, args.k)
    payload = {"k":args.k,"document_count":len(docs),"chunk_count":len(chunks),"results":records}
    (ROOT/args.output).write_text(json.dumps(payload,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    print(f"\nDetailed results written to {args.output}")

if __name__ == "__main__": main()
