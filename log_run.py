#log a new evaluation run to experiments.csv
import argparse, csv, json, subprocess, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
FIELDS=["timestamp_utc","version","change","k","recall_at_k","direct","paraphrase","keyword","multi_concept","scenario","notes"]

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--version",choices=["v0","v1"],required=True)
    p.add_argument("--change",required=True,help="Describe exactly what changed")
    p.add_argument("--k",type=int,default=5)
    p.add_argument("--notes",default="")
    args=p.parse_args()
    # Run the shared evaluator to ensure the logged numbers come from a fresh run.
    subprocess.run([sys.executable,str(ROOT/"eval_recall.py"),"--k",str(args.k),"--output","eval_results.json"],cwd=ROOT,check=True)
    results=json.loads((ROOT/"eval_results.json").read_text(encoding="utf-8"))["results"][args.version]
    avg=sum(r["recall"] for r in results)/len(results)
    grouped={t:[] for t in ("direct","paraphrase","keyword","multi_concept","scenario")}
    for r in results: grouped[r["question_type"]].append(r["recall"])
    from datetime import datetime, timezone
    row={"timestamp_utc":datetime.now(timezone.utc).isoformat(timespec="seconds"),"version":args.version,
      "change":args.change,"k":args.k,"recall_at_k":f"{avg:.4f}","notes":args.notes}
    for typ,vals in grouped.items(): row[typ]=f"{sum(vals)/len(vals):.4f}" if vals else ""
    path=ROOT/"experiments.csv"; exists=path.exists()
    with path.open("a",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=FIELDS)
        if not exists: writer.writeheader()
        writer.writerow(row)
    print(f"Logged {args.version} Recall@{args.k}={avg:.3f} to experiments.csv")

if __name__=="__main__": main()
