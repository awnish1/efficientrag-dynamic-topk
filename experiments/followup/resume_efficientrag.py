"""Generate and independently rescore all four arms using local Ollama. Standard library only."""
import argparse
import collections
import csv
import hashlib
import io
import json
import re
import sqlite3
import string
import urllib.request
from pathlib import Path

MODEL = 'llama3:8b'
SYSTEM = ('Answer the question using the passages when available. Give the shortest correct '
          'answer, without explanation. For a yes/no question give yes or no. '
          'If you cannot determine the answer, give unknown.')
SCHEMA = {'type':'object','properties':{'answer':{'type':'string'}},'required':['answer']}
OPTIONS = {'temperature':0, 'seed':42, 'num_ctx':8192, 'num_predict':96}

def api(path,body=None):
    request = urllib.request.Request('http://127.0.0.1:11434/api/'+path,
        data=json.dumps(body).encode() if body is not None else None,
        headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(request,timeout=900) as response:
        return json.load(response)

def normalize(text):
    text = text.lower().translate(str.maketrans('','',string.punctuation))
    return ' '.join(re.sub(r'\b(a|an|the)\b',' ',text).split())

def metrics(predicted,gold):
    p,g = normalize(predicted), normalize(gold)
    if p != g and (p in ('yes','no','noanswer') or g in ('yes','no','noanswer')):
        return 0,0.
    common = sum((collections.Counter(p.split()) & collections.Counter(g.split())).values())
    return int(p==g), (2*common/(len(p.split())+len(g.split())) if common else 0.)

def read(path):
    return json.loads(path.read_text())

def sha(data):
    return hashlib.sha256(data).hexdigest()

def run(root, only_score, reported_miss=False):
    manifest = read(root/'manifest.json')
    questions = read(root/'questions.json')
    methods = list(manifest['arms'])
    assert len(questions) == len({q['id'] for q in questions}) == manifest['count']
    assert sha(json.dumps(questions,sort_keys=True).encode()) == manifest['questions_hash']
    assert set(methods) == {'fixed_k5','fixed_k10','fixed_k15','dynamic'}
    paths = [(m,q,root/m/(q['id']+'.json')) for m in methods for q in questions]
    # Require complete inputs before spending time on generation.
    input_hashes = {str(path.relative_to(root)):sha(path.read_bytes()) for _,_,path in paths}
    output = root/'answers'
    if only_score and not (output/'predictions.sqlite').is_file():
        raise RuntimeError('No saved predictions to rescore.')
    output.mkdir(exist_ok=True)
    meta_path = output/'generation.json'
    settings = dict(model=MODEL, system=SYSTEM, schema=SCHEMA, options=OPTIONS, inputs=input_hashes,
                    scorer_sha=sha(Path(__file__).read_bytes()),manifest_sha=sha((root/'manifest.json').read_bytes()))
    if not only_score:
        installed = api('tags')['models']
        match = next((m for m in installed if m['name']==MODEL),None)
        if match is None:
            raise RuntimeError('Install the model with ollama pull llama3:8b')
        settings.update(digest=match['digest'],ollama_version=api('version')['version'])
    original = (root / 'score.py').read_bytes()
    if sha(original.strip()) != 'cd212af6f763fc9d04a6cf600f4ccd8ca25e99be049b1bfbe8c172b3ee8505c9':
        raise RuntimeError('Expected the original score.py from the Colab archive.')
    if not meta_path.exists() or not (output/'predictions.sqlite').is_file():
        raise RuntimeError('Point --root to the interrupted run with saved predictions.')
    settings['scorer_sha'] = sha(original)
    if meta_path.exists():
        recorded = read(meta_path)
        if any(recorded.get(k)!=v for k,v in settings.items()):
            raise RuntimeError('Inputs, generator, or settings changed. Start a separate output directory.')
    elif only_score:
        raise RuntimeError('Missing generation manifest.')
    else:
        meta_path.write_text(json.dumps(settings,indent=2))
    repair = dict(original_scorer=sha(original), resume_scorer=sha(Path(__file__).read_bytes()),
                  policy='Empty or non-string answer values count as zero EM and F1 for all methods.')
    (output/'scorer_repair.json').write_text(json.dumps(repair,indent=2))
    with sqlite3.connect(output/'predictions.sqlite') as db:
        db.execute('CREATE TABLE IF NOT EXISTS predictions (method TEXT, qid TEXT, response TEXT, PRIMARY KEY(method,qid))')
        summary = []
        for method in methods:
            records = []
            for m,q,path in paths:
                if m!=method:
                    continue
                trace = read(path)
                assert trace['method']==m and trace['id']==q['id']
                key = (method,q['id'])
                old = db.execute('SELECT response FROM predictions WHERE method=? AND qid=?',key).fetchone()
                if (reported_miss and not only_score and old is None
                        and key == ('fixed_k5', '5ae005b555429942ec259bec')):
                    response = dict(answer='', prompt_tokens=None, output_tokens=None,
                                    status='unusable_answer_reported_by_original_scorer')
                    with db:
                        db.execute('INSERT INTO predictions VALUES (?,?,?)', (*key,json.dumps(response)))
                    old = (json.dumps(response),)
                if old is None:
                    if only_score:
                        raise RuntimeError(f'Incomplete predictions: {key}')
                    passages = '\n\n'.join(d['title']+'\n'+d['text'] for d in trace['context'])
                    prompt = f"Passages:\n{passages}\n\nQuestion: {q['question']}"
                    reply = api('chat',dict(model=MODEL,stream=False,format=SCHEMA,options=OPTIONS,
                        messages=[{'role':'system','content':SYSTEM},{'role':'user','content':prompt}]))
                    if not reply.get('done') or reply.get('done_reason')=='length':
                        raise RuntimeError(f'Incomplete generation for {key}')
                    answer = json.loads(reply['message']['content'])['answer']
                    if not isinstance(answer,str) or not answer.strip():
                        answer = ''
                    response = dict(answer=answer,prompt_tokens=reply.get('prompt_eval_count'),output_tokens=reply.get('eval_count'))
                    with db:
                        db.execute('INSERT INTO predictions VALUES (?,?,?)',(*key,json.dumps(response)))
                else:
                    response = json.loads(old[0])
                em,f1=metrics(response['answer'],q['answer']) if response['answer'].strip() else (0, 0.)
                records.append(dict(id=q['id'],method=m,question=q['question'],gold=q['answer'],**response,
                                    context_ids=[d['id'] for d in trace['context']],em=em,f1=f1))
                if len(records)%10==0:
                    print(f'{m}: {len(records)}/{len(questions)}',flush=True)
            (output/(method+'.jsonl')).write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in records))
            summary.append(dict(method=method,questions=len(records),exact_matches=sum(r['em'] for r in records),
                strict_em_pct=100*sum(r['em'] for r in records)/len(records),token_f1_pct=100*sum(r['f1'] for r in records)/len(records)))
        buffer=io.StringIO()
        writer=csv.DictWriter(buffer,fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
        (output/'scores.csv').write_text(buffer.getvalue())
        print(buffer.getvalue())

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parent)
    p.add_argument('--score-only', action='store_true')
    p.add_argument('--record-reported-miss',action='store_true',help='Record the documented unusable K=5 response if absent.')
    args=p.parse_args()
    run(args.root,args.score_only,args.record_reported_miss)