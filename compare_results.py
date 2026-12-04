"""Compare saved retrieval JSONL files; final-context metrics require an explicitly identified selector."""
import argparse
from collections import Counter
import csv
import hashlib
import importlib.util
import json
from pathlib import Path


def read(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def hops(record):
    return [record[k] for k in sorted((k for k in record if str(k).isdigit()),key=int)]


def ids(documents):
    return {alias for d in documents for alias in d['id'].split('//')}


def pair_rows(baseline,dynamic):
    def keyed(rows):
        mapping={r['query']:r for r in rows}
        if len(mapping)!=len(rows):raise ValueError('Duplicate question text; use unique question IDs before pairing')
        return mapping
    b,d=keyed(baseline),keyed(dynamic)
    if not b or set(b)!=set(d):raise ValueError('Both files must contain exactly the same nonempty question set')
    for q in b:
        if set(b[q]['oracle'])!=set(d[q]['oracle']):raise ValueError(f'Gold IDs differ for {q!r}')
        if b[q]['answer']!=d[q]['answer']:raise ValueError(f'Reference answers differ for {q!r}')
    return list(b.values()),[d[q] for q in b]


def load_selector(specification):
    path,name=specification.rsplit(':',1)
    path=Path(path).resolve()
    spec=importlib.util.spec_from_file_location('original_context_selector',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    function=getattr(module,name)
    return function,{'path':str(path),'function':name,'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
                     'variant_name':getattr(module,'VARIANT_NAME','external_selector'),
                     'variant_status':getattr(module,'VARIANT_STATUS','external_provenance_not_verified')}


def selected_context(record,selector):
    # Annotation-free input prevents accidental use of answers/gold in context selection.
    clean={'query':record['query']}
    clean.update({str(k):{'query':v['query'],'filter_input':v.get('filter_input',''),'docs':v['docs']}
                  for k,v in record.items() if str(k).isdigit()})
    selected=selector(json.loads(json.dumps(clean)))
    if not isinstance(selected,list) or len(selected)>10:
        raise ValueError('Supplied selector must return a list of <=10 passage dictionaries')
    raw=[d for h in hops(record) for d in h['docs']]
    seen=set()
    for d in selected:
        if not isinstance(d,dict) or not {'id','text'}<=set(d):raise ValueError('Selector must preserve passage IDs and text')
        if d['id'] in seen:raise ValueError('Supplied context selector returned duplicate IDs')
        seen.add(d['id'])
        if not any(x['id']==d['id'] and x['text']==d['text'] for x in raw):
            raise ValueError('Selected context contains a passage absent from retrieval')
    return selected


def summarize(rows, selector=None, assumed_k=None, runtime=None):
    n=len(rows)
    if not n:raise ValueError('No examples')
    total_gold=raw_found=retained_found=any_retained=all_retained=both_retained=0
    total_entries=rounds=context_count=changed_questions=0
    distribution=Counter();unknown_k=0
    selected=[]
    for r in rows:
        gold=set(r['oracle'])
        if not gold:raise ValueError('Empty gold set')
        hs=hops(r)
        if len(hs)>4:raise ValueError('More than four retrieval rounds')
        raw=[d for h in hs for d in h['docs']]
        total_gold+=len(gold);raw_found+=len(gold&ids(raw))
        total_entries+=len(raw);rounds+=len(hs)
        ks=[]
        for h in hs:
            k=h.get('selected_k',assumed_k)
            if k is None:unknown_k+=1
            elif type(k) is not int or k<1:raise ValueError('Invalid selected_k')
            else:distribution[k]+=1;ks.append(k)
        changed_questions+=int(len(set(ks))>1)
        if selector:
            context=selected_context(r,selector);found=gold&ids(context)
            retained_found+=len(found);any_retained+=bool(found);all_retained+=gold<=ids(context)
            both_retained+=len(gold)==2 and gold<=ids(context);context_count+=len(context)
            selected.append({'query':r['query'],'context_documents':context})
    result={'questions':n,'gold_documents':total_gold,'raw_gold_found':raw_found,'raw_gold_recall':raw_found/total_gold,
        'final_retained_gold_found':retained_found if selector else None,
        'final_retained_gold_recall':retained_found/total_gold if selector else None,
        'questions_both_gold_retained':both_retained if selector and all(len(set(r['oracle']))==2 for r in rows) else None,
        'questions_all_gold_retained':all_retained if selector else None,
        'questions_any_gold_retained':any_retained if selector else None,
        'average_retrieval_entries':total_entries/n,'average_selected_k':sum(k*v for k,v in distribution.items())/rounds if rounds and not unknown_k else None,
        'k_distribution':dict(sorted(distribution.items())), 'unknown_k_rounds':unknown_k,
        'average_rounds':rounds/n,'average_final_context_documents':context_count/n if selector else None,
        'retrieval_runtime_seconds':runtime,'average_runtime_seconds':runtime/n if runtime is not None else None,
        'questions_with_k_changes':changed_questions if not unknown_k else None,
        'answer_em':None,'answer_token_f1':None,'answer_metrics_status':'not_evaluated',
        'context_metrics_status':'provided_selector_executed' if selector else 'not_evaluated_no_selector_selected'}
    return result,selected


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--baseline',required=True);p.add_argument('--dynamic',required=True)
    p.add_argument('--baseline-k',type=int,default=10)
    p.add_argument('--context-selector',help='/absolute/path/to/original_adapter.py:assemble_context')
    p.add_argument('--baseline-runtime-seconds',type=float)
    p.add_argument('--dynamic-manifest',help='Manifest from run_retrieval.py')
    p.add_argument('--output-dir',required=True)
    a=p.parse_args();baseline,dynamic=pair_rows(read(a.baseline),read(a.dynamic))
    selector,selector_info=load_selector(a.context_selector) if a.context_selector else (None,None)
    runtime=None;manifest=None
    if a.dynamic_manifest:
        manifest=json.loads(Path(a.dynamic_manifest).read_text())
        if manifest.get('status')!='complete':raise ValueError('Dynamic run is not complete')
        if manifest.get('output_sha256')!=hashlib.sha256(Path(a.dynamic).read_bytes()).hexdigest():
            raise ValueError('Dynamic manifest does not belong to this result file')
        runtime=manifest['retrieval_runtime_seconds']
    b,bc=summarize(baseline,selector,a.baseline_k,a.baseline_runtime_seconds)
    d,dc=summarize(dynamic,selector,None,runtime)
    out=Path(a.output_dir);out.mkdir(parents=True,exist_ok=False)
    report={'baseline':b,'dynamic':d,'context_selector':selector_info,
            'baseline_k_source':'explicit CLI assumption for rounds lacking selected_k',
            'baseline_runtime_source':'user_supplied' if a.baseline_runtime_seconds is not None else 'unavailable',
            'comparability':'Question set, gold IDs and answers checked. Historical hardware/checkpoint/corpus identity not independently verified; compare manifests before causal claims.',
            'data_kind':'synthetic_not_research' if any(r.get('data_kind')=='synthetic_not_research' for r in baseline+dynamic) else 'saved_retrieval_outputs',
            'input_hashes':{name:hashlib.sha256(Path(path).read_bytes()).hexdigest() for name,path in [('baseline',a.baseline),('dynamic',a.dynamic)]}}
    (out/'comparison.json').write_text(json.dumps(report,indent=2))
    with (out/'comparison.csv').open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['approach']+list(b));w.writeheader()
        for name,row in [('fixed',b),('dynamic',d)]:w.writerow({'approach':name,**row,'k_distribution':json.dumps(row['k_distribution'])})
    if selector:
        for name,contexts in [('baseline',bc),('dynamic',dc)]:
            with (out/(name+'_final_contexts.jsonl')).open('x') as f:
                for c in contexts:f.write(json.dumps(c)+'\n')
    print(json.dumps(report,indent=2))
    if d['questions_with_k_changes']==0:print('No within-question K changes observed; do not claim meaningful per-hop adaptation.')

if __name__=='__main__':main()
