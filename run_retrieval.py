"""Run the isolated, restored pipeline without installing dependencies or rebuilding indexes."""
import argparse
from dataclasses import asdict
import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import platform
import sys
import time


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()


def install_eval_dropout(torch):
    """Explicit process-local inference compatibility; never modifies model files."""
    import transformers.models.deberta_v2.modeling_deberta_v2 as module
    if hasattr(module,'StableDropout'):return 'native_StableDropout'
    class InferenceOnlyStableDropout(torch.nn.Module):
        def __init__(self, drop_prob):
            super().__init__();self.drop_prob=drop_prob
        def forward(self, x):
            if self.training:
                raise RuntimeError('StableDropout compatibility is inference-only; call eval(), never train')
            return x
    probe=torch.tensor([1.,-2.])
    assert torch.equal(InferenceOnlyStableDropout(0.2).eval()(probe),probe)
    module.StableDropout=InferenceOnlyStableDropout
    return 'explicit_eval_identity_shim'


def strip_added(record):
    record=json.loads(json.dumps(record))
    for k in ['topk_policy','complexity','topk_configuration','retrieval_pipeline_seconds']:record.pop(k,None)
    for k,v in record.items():
        if str(k).isdigit():
            for key in ['selected_k','selection_reason','evidence_signals','next_k_decision','search_seconds']:v.pop(key,None)
    return record


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo',required=True)
    p.add_argument('--labeler_ckpt',required=True);p.add_argument('--filter_ckpt',required=True)
    p.add_argument('--topk_policy',choices=['fixed','dynamic'],default='fixed')
    p.add_argument('--topk',type=int,default=10);p.add_argument('--topk_config')
    p.add_argument('--suffix',default='dynamic-topk-v1');p.add_argument('--output-dir',required=True)
    p.add_argument('--limit',type=int,default=5)
    p.add_argument('--stable-dropout-compat',action='store_true')
    p.add_argument('--verify-fixed',action='store_true',help='Also compare fixed-K traces with untouched restored loop')
    p.add_argument('--preflight-only',action='store_true')
    a=p.parse_args();repo=Path(a.repo).resolve();out=Path(a.output_dir).resolve()
    if not 1<=a.limit<=100:p.error('limit must be 1..100')
    if Path(a.suffix).name!=a.suffix or not a.suffix:p.error('suffix must be a filename component')
    out.mkdir(parents=True,exist_ok=False)
    corpus=repo/'data/corpus/hotpotQA/corpus.jsonl'
    evaluation=repo/'data/next_query_extracted/hotpotQA/valid.jsonl'
    index=repo/'data/corpus/hotpotQA/contriever'
    paths={'retrieval_source':repo/'src/efficientrag_retrieve.py','corpus':corpus,'evaluation':evaluation,
           'index':index/'index.faiss','index_meta':index/'index_meta.faiss'}
    for name,base in [('labeler',Path(a.labeler_ckpt)),('filter',Path(a.filter_ckpt))]:
        paths[name+'_config']=base/'config.json'
        weights=sorted(base.glob('*.safetensors'))+sorted(base.glob('pytorch_model*.bin'))
        if not weights:paths[name+'_weights']=base/'model.safetensors'
        for i,w in enumerate(weights):paths[name+f'_weights_{i}']=w
    packages={}
    for name in ['torch','transformers','tokenizers','faiss-cpu','spacy']:
        try:packages[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:packages[name]=None
    report={'status':'preflight','python':sys.version,'platform':platform.platform(),'packages':packages,
            'paths':{k:str(v) for k,v in paths.items()},'missing':[str(v) for v in paths.values() if not v.is_file()],
            'arguments':vars(a)}
    manifest=out/'manifest.json'
    def save():manifest.write_text(json.dumps(report,indent=2))
    save()
    if report['missing']:
        report['status']='blocked_missing_resources';save();print(json.dumps(report,indent=2));return 2
    if a.preflight_only:print('Files found; model loading and GPU validation still required.');return 0
    try:
        sys.path.insert(0,str(repo/'src'))
        from efficient_rag.dynamic_topk import DynamicTopK
        config=json.loads(Path(a.topk_config).read_text()) if a.topk_config else None
        policy=DynamicTopK(a.topk_policy,a.topk,config)
        import torch
        if not torch.cuda.is_available():raise RuntimeError('Existing inference uses .cuda(); a CUDA GPU runtime is required')
        report['gpu']=torch.cuda.get_device_name(0)
        report['dropout_compatibility']=install_eval_dropout(torch) if a.stable_dropout_compat else 'unchanged_runtime'
        import efficientrag_retrieve as pipe
        import faiss
        dataset=[json.loads(s) for s in evaluation.read_text().splitlines() if s.strip()]
        docs=[json.loads(s) for s in corpus.read_text().splitlines() if s.strip()]
        if len(dataset)!=100 or len(docs)!=991:raise ValueError('Expected original 100 questions and 991 passages')
        if faiss.read_index(str(index/'index.faiss')).ntotal!=991:raise ValueError('Expected 991 FAISS vectors')
        if max(policy.config.levels if a.topk_policy=='dynamic' else [a.topk])>991:raise ValueError('K exceeds corpus')
        if pipe.MAX_ITER!=4:raise ValueError('Original four-round safeguard changed')
        if pipe.MODEL_PATH not in ('microsoft/deberta-v3-small',a.labeler_ckpt) and not Path(pipe.MODEL_PATH).exists():
            raise ValueError(f'Restored tokenizer path is unavailable: {pipe.MODEL_PATH}; restore your working config')
        report['hashes']={k:sha(v) for k,v in paths.items()}
        report['source_hashes']={str(f.relative_to(repo)):sha(f) for f in sorted((repo/'src').rglob('*.py'))}
        report['policy_configuration']=asdict(policy.config)
        report['question_ids']=[d['id'] for d in dataset[:a.limit]]
        report['status']='loading_models';save()
        os.chdir(repo)
        def load_checked(cls,path,**kwargs):
            model,info=cls.from_pretrained(path,output_loading_info=True,**kwargs)
            if any(info.get(k) for k in ['missing_keys','unexpected_keys','mismatched_keys','error_msgs']):
                raise RuntimeError(f'Checkpoint loading discrepancy for {path}: {info}')
            model=model.cuda().eval()
            if any(m.training for m in model.modules()):raise RuntimeError('Model has training modules enabled')
            return model,info
        labeler,li=load_checked(pipe.DebertaForSequenceTokenClassification,a.labeler_ckpt,token_labels=2,sequence_labels=2)
        filter_model,fi=load_checked(pipe.DebertaV2ForTokenClassification,a.filter_ckpt,num_labels=2)
        tokenizer=pipe.DebertaV2Tokenizer.from_pretrained(pipe.MODEL_PATH)
        retriever=pipe.Retriever(passage_path=str(corpus),passage_embedding_path=str(index),index_path_dir=str(index),model_type='contriever')
        report['loading_info']={'labeler':li,'filter':fi}
        # Repeat identical real inputs to catch inference mode or loading instability.
        nlp=pipe.spacy.load('en_core_web_sm')
        with torch.inference_mode():
            texts=[d['text'] for d in docs[:2]];q=dataset[0]['question']
            first=pipe.label_info(labeler,tokenizer,nlp,q,texts)
            if first!=pipe.label_info(labeler,tokenizer,nlp,q,texts):raise AssertionError('Labeler inference is not repeatable')
            f1=pipe.filter_query(filter_model,tokenizer,nlp,q,first[0])
            if f1!=pipe.filter_query(filter_model,tokenizer,nlp,q,first[0]):raise AssertionError('Filter inference is not repeatable')
        report['model_behavior_checks']='checkpoint keys matched; eval mode; repeatable label/token and Filter outputs'
        if a.verify_fixed:
            spec=importlib.util.spec_from_file_location('restored_original',repo/'efficientrag_retrieve.before_dynamic.py')
            original=importlib.util.module_from_spec(spec);spec.loader.exec_module(original)
            with torch.inference_mode():
                expected=list(original.efficient_rag(labeler,filter_model,retriever,tokenizer,dataset[:a.limit],top_k=a.topk))
                actual=list(pipe.efficient_rag(labeler,filter_model,retriever,tokenizer,dataset[:a.limit],top_k=a.topk,topk_policy='fixed'))
            if [strip_added(r) for r in actual]!=[strip_added(r) for r in expected]:raise AssertionError('Fixed mode changed original retrieval traces')
            report['fixed_parity']='passed'
        report['status']='running';save()
        output=out/f'hotpotQA-{a.suffix}.jsonl'
        torch.cuda.synchronize();start=time.perf_counter()
        with output.open('x') as f, torch.inference_mode():
            for r in pipe.efficient_rag(labeler,filter_model,retriever,tokenizer,dataset[:a.limit],top_k=a.topk,
                                       topk_policy=a.topk_policy,topk_config=config):
                f.write(json.dumps(r)+'\n');f.flush()
        torch.cuda.synchronize()
        report['retrieval_runtime_seconds']=time.perf_counter()-start
        if any(sha(paths[k])!=report['hashes'][k] for k in paths):raise AssertionError('An input artifact changed during inference')
        report.update(status='complete',output=str(output),output_sha256=sha(output),questions=a.limit)
        report['contriever_revision']=getattr(retriever.embedder.embedder.model.config,'_commit_hash',None)
        save();print(json.dumps(report,indent=2));return 0
    except Exception as e:
        report.update(status='failed',error=f'{type(e).__name__}: {e}');save();raise

if __name__=='__main__':sys.exit(main())
