"""Patch a copy of the user's restored source. Never patch the original checkout."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parent


def once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f'Unsupported source: expected one anchor {old[:100]!r}; inspect source, do not force patch')
    return text.replace(old,new,1)


def integrate(source):
    tree=ast.parse(source)
    functions={n.name:n for n in tree.body if isinstance(n,ast.FunctionDef)}
    for name in ['efficient_rag','label_info','filter_query','parse_args','main']:
        if name not in functions:raise ValueError(f'Missing actual source interface: {name}')
    if 'topk_policy' in source or 'DynamicTopK' in source:
        raise ValueError('Source already contains a Top-K extension; use the restored baseline checkout')
    assignments=[n for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='MAX_ITER' for t in n.targets)]
    if len(assignments)!=1 or ast.literal_eval(assignments[0].value)!=4:
        raise ValueError('Expected original MAX_ITER = 4 safeguard')
    lines=source.splitlines(True)
    fn=functions['efficient_rag'];block=''.join(lines[fn.lineno-1:fn.end_lineno])
    block=once(block,'    top_k: int = 10,\n','    top_k: int = 10,\n    topk_policy: str = "fixed",\n    topk_config: dict = None,\n')
    block=once(block,'    nlp = spacy.load("en_core_web_sm")',
        '    controller = DynamicTopK(topk_policy, top_k, topk_config)\n    nlp = spacy.load("en_core_web_sm")')
    block=once(block,'        query = sample["question"]',
        '        query = sample["question"]\n        question_start = time.perf_counter()\n        initial = controller.start(query)\n        selected_k = initial["selected_k"]\n        selection = initial')
    block=once(block,'        while iter < MAX_ITER:',
        '        sample_chunks["topk_policy"] = topk_policy\n        sample_chunks["complexity"] = initial\n        sample_chunks["topk_configuration"] = asdict(controller.config)\n        while iter < MAX_ITER:')
    block=once(block,'            chunks = retriever.search(query, top_k=top_k)[0]',
        '            search_start = time.perf_counter()\n            batches = retriever.search(query, top_k=selected_k)\n            chunks = batches[0] if batches else []\n            search_seconds = time.perf_counter() - search_start')
    block=once(block,'            infos, labels = label_info(labeler, tokenizer, nlp, query, chunk_texts)',
        '            infos, labels = (label_info(labeler, tokenizer, nlp, query, chunk_texts)\n                             if chunks else ([], []))\n            evidence, proposal = controller.observe(chunks, labels, infos)')
    block=once(block,'                "docs": [],',
        '                "docs": [],\n                "selected_k": selected_k,\n                "selection_reason": selection["selection_reason"],\n                "evidence_signals": evidence,\n                "next_k_decision": dict(proposal, applied=False),\n                "search_seconds": search_seconds,')
    # Keep the original condition and break exactly intact. Set logging AFTER it.
    block=once(block,'            filter_input, query = filter_query(',
        '            sample_chunks[iter]["next_k_decision"]["applied"] = iter + 1 < MAX_ITER\n            filter_input, query = filter_query(')
    block=once(block,'            iter += 1',
        '            selected_k = proposal["selected_k"]\n            selection = proposal\n            iter += 1')
    block=once(block,'        yield sample_chunks',
        '        sample_chunks["retrieval_pipeline_seconds"] = time.perf_counter() - question_start\n        yield sample_chunks')
    # Replace only the loop function. The Labeler/Filter helpers remain byte-identical.
    source=''.join(lines[:fn.lineno-1])+block+''.join(lines[fn.end_lineno:])
    source=once(source,'import argparse\n','import argparse\nimport time\nfrom dataclasses import asdict\nfrom efficient_rag.dynamic_topk import DynamicTopK\n')
    source=once(source,'    return parser.parse_args()',
        '    parser.add_argument("--topk_policy", choices=["fixed", "dynamic"], default="fixed")\n    parser.add_argument("--topk_config", help="Policy JSON path")\n    return parser.parse_args()')
    source=once(source,'labeler, filter, retriever, tokenizer, dataset, top_k=opt.topk\n',
        'labeler, filter, retriever, tokenizer, dataset, top_k=opt.topk,\n            topk_policy=opt.topk_policy,\n            topk_config=json.load(open(opt.topk_config)) if opt.topk_config else None\n')
    # Baseline results must never be overwritten, even through the original main.
    source=once(source,'with open(output_path, "w+", encoding="utf-8")',
        'with open(output_path, "x", encoding="utf-8")')
    ast.parse(source)
    after=ast.parse(source)
    for name in ['label_info','filter_query','build_labeler_input','build_filter_input']:
        original=functions[name]
        changed=next(n for n in after.body if isinstance(n,ast.FunctionDef) and n.name==name)
        if ast.dump(original,include_attributes=False)!=ast.dump(changed,include_attributes=False):
            raise AssertionError(f'Unexpected model-interface change: {name}')
    return source


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo',required=True);p.add_argument('--destination',required=True)
    a=p.parse_args();repo=Path(a.repo).resolve();dest=Path(a.destination).resolve()
    if dest==repo or dest.is_relative_to(repo):raise ValueError('Use a destination outside the original checkout')
    source=repo/'src/efficientrag_retrieve.py'
    patched=integrate(source.read_text())  # All compatibility checks BEFORE writing.
    if dest.exists():raise FileExistsError(dest)
    dest.mkdir(parents=True)
    shutil.copytree(repo/'src',dest/'src',ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copy2(source,dest/'efficientrag_retrieve.before_dynamic.py')
    (dest/'src/efficientrag_retrieve.py').write_text(patched)
    shutil.copy2(ROOT/'src/efficient_rag/dynamic_topk.py',dest/'src/efficient_rag/dynamic_topk.py')
    for name in ['data','model_cache']:
        if (repo/name).exists():(dest/name).symlink_to(repo/name,target_is_directory=True)
    manifest={'original_repo':str(repo),'original_retrieval_sha256':sha(source),
              'patched_retrieval_sha256':sha(dest/'src/efficientrag_retrieve.py'),
              'copied_source_hashes':{str(f.relative_to(repo)):sha(f) for f in sorted((repo/'src').rglob('*.py'))},
              'note':'Source copied; data/model_cache linked. Run via run_retrieval.py, which requires an existing index.'}
    (dest/'integration_manifest.json').write_text(json.dumps(manifest,indent=2))
    print('Prepared isolated source:',dest)

if __name__=='__main__':main()
