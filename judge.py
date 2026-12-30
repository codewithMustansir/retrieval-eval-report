#create a CSV file with the following columns: id, question, answer, citations, faithfulness_score_1_to_5, judge_reason, judge_error_notes, i_agree
import argparse, csv, json, os
from pathlib import Path
from dotenv import load_dotenv
from google import genai
from src.loader import load_documents
from src.chunker import chunk_documents
from src.embedder import Embedder, load_or_create_vectors
from retrievers import hybrid_search
from llm import generate

ROOT=Path(__file__).resolve().parent
FIELDS=["id","question","answer","citations","faithfulness_score_1_to_5","judge_reason","judge_error_notes","i_agree"]

#function to judge a single question-answer pair for faithfulness against the retrieved evidence using the LLM API
def judge_one(client, model, question, answer, evidence):
    prompt=("Evaluate whether the answer is supported by the supplied evidence. "
      "Score faithfulness from 1 (unsupported/contradicted) to 5 (fully supported). "
      "Do not reward outside knowledge. Return JSON only with integer score and concise reason.\n"
      f"QUESTION: {question}\nANSWER: {answer}\nEVIDENCE: {evidence}")
    response=client.models.generate_content(model=model,contents=prompt,
      config={"response_mime_type":"application/json","temperature":0,
              "response_schema":{"type":"OBJECT","properties":{"score":{"type":"INTEGER"},"reason":{"type":"STRING"}},"required":["score","reason"]}})
    data=json.loads(response.text)
    score=max(1,min(5,int(data["score"])))
    return score,str(data["reason"])

def main():
    load_dotenv()
    p=argparse.ArgumentParser()
    p.add_argument("--version",choices=["v1"],default="v1")
    p.add_argument("-n",type=int,default=10)
    p.add_argument("--output",default="faithfulness_review.csv")
    args=p.parse_args()
    key=os.getenv("GEMINI_API_KEY")
    if not key: raise SystemExit("GEMINI_API_KEY is required for the LLM judge; set it in .env")
    model=os.getenv("GEMINI_MODEL","gemini-3.5-flash-lite")
    client=genai.Client(api_key=key)
    golden=json.loads((ROOT/"golden.json").read_text(encoding="utf-8"))[:args.n]
    docs=load_documents(ROOT/"data"); chunks=chunk_documents(docs)
    embedder=Embedder(); vectors=load_or_create_vectors(chunks,ROOT/"vector_store",embedder)
    
    import time

    output_path = ROOT / args.output

    # Preserve previously completed judgments when rerunning.
    existing = {}
    if output_path.exists():
        with output_path.open("r", newline="", encoding="utf-8-sig") as f:
            existing = {row["id"]: row for row in csv.DictReader(f)}

    new_file = not output_path.exists() or output_path.stat().st_size == 0

    with output_path.open("a", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)

        if new_file:
            writer.writeheader()
            f.flush()

        for item in golden:
            if item["id"] in existing:
                print(f'{item["id"]}: already saved, skipping')
                continue

            qvec = embedder.encode([item["question"]])[0]
            retrieved = hybrid_search(
                item["question"], qvec, chunks, vectors, top_k=5
            )
            result = generate(item["question"], retrieved)
            evidence = "\n\n".join(
                f'[{c["chunk_id"]}] {c["text"]}' for c in retrieved
            )

            # Retry temporary judge API/network failures.
            for attempt in range(3):
                try:
                    score, reason = judge_one(
                        client, model, item["question"],
                        result["answer"], evidence
                    )
                    break
                except Exception as exc:
                    if attempt == 2:
                        print(f'{item["id"]}: failed after 3 attempts: {exc}')
                        raise SystemExit(1)
                    wait = 2 ** (attempt + 1)
                    print(f'{item["id"]}: temporary error; retrying in {wait}s')
                    time.sleep(wait)

            row = {
                "id": item["id"],
                "question": item["question"],
                "answer": result["answer"],
                "citations": json.dumps(
                    result.get("citations", []), ensure_ascii=False
                ),
                "faithfulness_score_1_to_5": score,
                "judge_reason": reason,
                "judge_error_notes": "",
                "i_agree": ""
            }

            writer.writerow(row)
            f.flush()
            existing[item["id"]] = row
            print(f'{item["id"]}: judge score {score}/5 (saved)')

    print(f"Saved {len(existing)} judged answers to {args.output}.")
    print("Fill judge_error_notes and i_agree by hand.")

if __name__=="__main__": main()
