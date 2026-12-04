"""Small simulated smoke run; no real retrieval/model performance is measured."""
import argparse
import csv
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'tests'))
from test_dynamic_topk import loop,integrate,ORIGINAL,FakeRetriever,sample
from compare_results import summarize,pair_rows


def main():
    p=argparse.ArgumentParser();p.add_argument('--output-dir',required=True);a=p.parse_args()
    out=Path(a.output_dir);out.mkdir(parents=True,exist_ok=False)
    examples=[sample(q) for q in ['Who wrote Hamlet?',
        'Were Scott Derrickson and Ed Wood of the same nationality?',
        'Which author who wrote the novel that inspired a film was born earlier and received more awards than its director?']]
    results={};metrics=[]
    for mode in ['fixed','dynamic']:
        ret=FakeRetriever()
        rows=list(loop(integrate(ORIGINAL))(None,None,ret,None,examples,top_k=10,topk_policy=mode))
        for r in rows:r['data_kind']='synthetic_not_research'
        results[mode]=rows
        with (out/f'{mode}.jsonl').open('x') as f:
            for r in rows:f.write(json.dumps(r)+'\n')
        m,_=summarize(rows);m={'approach':mode,'data_kind':'synthetic_not_research',**m};metrics.append(m)
    pair_rows(results['fixed'],results['dynamic'])
    (out/'summary.json').write_text(json.dumps(metrics,indent=2))
    with (out/'summary.csv').open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(metrics[0]));w.writeheader();w.writerows(metrics)
    print(json.dumps([{k:r[k] for k in ['approach','data_kind','k_distribution','questions_with_k_changes']} for r in metrics],indent=2))

if __name__=='__main__':main()
