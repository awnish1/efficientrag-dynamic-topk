"""New matched four-arm retrieval experiment. Run in the Colab environment."""
import argparse
import hashlib
import runpy
import json
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import faiss
import pyarrow.parquet as pq
import torch
from huggingface_hub import HfApi, hf_hub_download
from transformers import AutoModel, AutoTokenizer, DebertaV2ForTokenClassification, DebertaV2Tokenizer

EXT_SHA = "19043d0b66b7aaf6d85721ab5e286fb4064c0316"
UP_SHA = "47c38cf88a35a18aa3f1864836acd5cffb314992"
DATA = "hotpotqa/hotpot_qa"
RETRIEVER = "facebook/contriever-msmarco"
LABELER = "Necent/efficientrag-labeler-mdeberta-v3-base"
FILTER = "Necent/efficientrag-filter-mdeberta-v3-base"
TOKENIZER = "microsoft/mdeberta-v3-base"
ARMS = {"fixed_k5": 5, "fixed_k15": 15, "fixed_k10": 10, "dynamic": 10}

def digest(data):
    return hashlib.sha256(data).hexdigest()

def write(path, data):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2))
    temp.replace(path)

def lock(path, data):
    if path.exists() and json.loads(path.read_text()) != data:
        raise RuntimeError(f"Settings changed. Choose a new experiment directory: {path}")
    write(path, data)

def load_samples(revision, n):
    api = HfApi()
    shards = sorted(x for x in api.list_repo_files(DATA, repo_type="dataset", revision=revision)
                    if x.startswith("distractor/") and "validation" in x and x.endswith(".parquet"))
    rows = []
    for shard in shards:
        path = hf_hub_download(DATA, shard, repo_type="dataset", revision=revision)
        for batch in pq.ParquetFile(path).iter_batches(batch_size=n):
            rows.extend(batch.to_pylist()[:n-len(rows)])
            if len(rows) == n:
                break
        if len(rows) == n:
            break
    if len(rows) != n or len({r["id"] for r in rows}) != n:
        raise ValueError("Could not select the requested unique validation questions.")
    return rows

def pairs(group, field):
    if isinstance(group, dict):
        return zip(group["title"], group[field], strict=True)
    return ((r["title"], r[field]) for r in group)

def dataset(rows):
    documents, examples = {}, []
    for r in rows:
        for title, sentences in pairs(r['context'], 'sentences'):
            body = ' '.join(s.strip() for s in sentences).strip()
            key = digest(json.dumps([title, body], ensure_ascii=False).encode())
            documents[key] = {'id':key, 'title':title, 'text':body}
        gold = sorted({t for t, _ in pairs(r['supporting_facts'],'sent_id')})
        examples.append(dict(id=r['id'],question=r['question'],answer=r['answer'],gold_titles=gold))
    return list(documents.values()), examples

class DenseSearch:
    def __init__(self, documents, revision):
        self.docs = documents
        self.tokenizer = AutoTokenizer.from_pretrained(RETRIEVER, revision=revision)
        self.encoder = AutoModel.from_pretrained(RETRIEVER, revision=revision).cuda().eval()
        self.index = faiss.IndexFlatIP(self.encoder.config.hidden_size)
        for start in range(0, len(documents), 16):
            self.index.add(self.encode([d['title']+' '+d['text'] for d in documents[start:start+16]]))

    def encode(self, texts):
        batch = self.tokenizer(texts, return_tensors='pt', padding=True,
                               truncation=True, max_length=512).to('cuda')
        tokens = self.encoder(**batch).last_hidden_state
        mask = batch.attention_mask.unsqueeze(-1)
        return ((tokens * mask).sum(1) / mask.sum(1)).float().cpu().numpy().copy()

    def search(self, query, top_k):
        _, ids = self.index.search(self.encode([query]), top_k)
        return [[self.docs[int(i)] for i in ids[0] if i >= 0]]

def load_pipeline(ext, upstream):
    sys.path[:0] = [str(ext), str(upstream/'src')]
    from prepare_copy import integrate
    from context_variants import first_occurrence_max10
    sys.path.insert(0,str(ext/"src"))
    from efficient_rag.model import DebertaForSequenceTokenClassification
    source = integrate((upstream/'src/efficientrag_retrieve.py').read_text())
    # Inject the search adapter and bypass only the unused upstream CLI I/O imports.
    for line in ['from retrievers import Retriever', 'from utils import load_jsonl, write_jsonl',
                 'from data_module.format import build_query_info_sentence']:
        assert source.count(line) == 1
        source = source.replace(line, '')
    pipe = ModuleType('fresh_pipeline')
    pipe.__file__ = str(upstream / "src" / "efficientrag_retrieve.py")
    pipe.Retriever = DenseSearch
    pipe.build_query_info_sentence = runpy.run_path(str(upstream/"src/data_module/format.py"))["build_query_info_sentence"]
    exec(compile(source, '<upstream-with-topk>', 'exec'), pipe.__dict__)
    original = pipe.label_info
    def batched(model, tok, nlp, q, chunks):
        infos, labels = [], []
        for i in range(0, len(chunks), 3):
            words, tags = original(model, tok, nlp, q, chunks[i:i+3])
            infos.extend(words)
            labels.extend(tags)
        return infos, labels
    pipe.label_info = batched
    return pipe, first_occurrence_max10, DebertaForSequenceTokenClassification

def checked(cls, repo, rev, **kwargs):
    model, info = cls.from_pretrained(repo, revision=rev, output_loading_info=True, **kwargs)
    for field in ['missing_keys','unexpected_keys','mismatched_keys','error_msgs']:
        if info.get(field):
            raise RuntimeError(f"{repo}: {field} = {info[field]}")
    return model.cuda().eval()

@torch.inference_mode()
def run(args):
    if not torch.cuda.is_available():
        raise RuntimeError('Select a GPU runtime in Colab.')
    folder = args.out
    folder.mkdir(parents=True, exist_ok=True)
    ext, upstream = Path('extension').resolve(), Path('upstream').resolve()
    for repo, sha in [(ext, EXT_SHA), (upstream, UP_SHA)]:
        assert subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip() == sha
    revfile = folder/'revisions.json'
    if revfile.exists():
        rev = json.loads(revfile.read_text())
    else:
        api = HfApi()
        rev = {repo: api.model_info(repo).sha for repo in [RETRIEVER, LABELER, FILTER, TOKENIZER]}
        rev[DATA] = api.dataset_info(DATA).sha
        write(revfile, rev)
    docs, examples = dataset(load_samples(rev[DATA], args.questions))
    assert len(docs) >= max(ARMS.values())
    config = json.loads((ext/'policy.json').read_text())
    manifest = dict(experiment='fresh-hotpotqa-four-depths-v1', revisions=rev, upstream=UP_SHA,
                    extension=EXT_SHA, policy=config, arms=ARMS, count=len(examples), corpus_size=len(docs),
                    sampling='first N distractor validation questions in file order; pool all context passages',
                    corpus_hash=digest(json.dumps(docs,sort_keys=True).encode()),
                    questions_hash=digest(json.dumps(examples,sort_keys=True).encode()),
                    runner_hash=digest(Path(__file__).read_bytes()), gpu=torch.cuda.get_device_name(0),
                    packages=subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True).splitlines())
    lock(folder/'manifest.json',manifest)
    lock(folder/'questions.json',examples)
    lock(folder/'corpus.json',docs)
    pipeline, select, labelclass = load_pipeline(ext,upstream)
    retriever = DenseSearch(docs,rev[RETRIEVER])
    tok = DebertaV2Tokenizer.from_pretrained(TOKENIZER,revision=rev[TOKENIZER])
    labeler = checked(labelclass,LABELER,rev[LABELER],sequence_labels=2,token_labels=2)
    filter_model = checked(DebertaV2ForTokenClassification,FILTER,rev[FILTER],num_labels=2)
    for method, depth in ARMS.items():
        directory = folder/method
        directory.mkdir(exist_ok=True)
        pending = [q for q in examples if not (directory/(q['id']+'.json')).is_file()]
        inputs = [dict(id=q['id'], question=q['question'], answer='', decomposed_questions={}) for q in pending]
        if not inputs:
            continue
        raw = pipeline.efficient_rag(labeler, filter_model, retriever, tok, inputs, top_k=depth,
                                     topk_policy='dynamic' if method=='dynamic' else 'fixed', topk_config=config)
        for q, trace in zip(pending, raw, strict=True):
            assert trace['query'] == q['question']
            trace = json.loads(json.dumps(trace))
            selected = select(trace)
            hops = [trace[str(i)] for i in range(4) if str(i) in trace]
            assert hops and all(len(h['docs']) == h['selected_k'] for h in hops)
            if method != 'dynamic':
                assert all(h['selected_k'] == depth for h in hops)
            write(directory/(q['id']+'.json'),dict(id=q['id'],method=method,context=selected,rounds=hops))
        print(method, 'complete', flush=True)
    print('Ready for answer generation:', folder)

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--questions',type=int,default=100,choices=range(2,101))
    run(p.parse_args())
