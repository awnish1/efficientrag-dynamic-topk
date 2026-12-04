import ast
import copy
import importlib.util
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace
import unittest
from dataclasses import asdict

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'src'))
from efficient_rag.dynamic_topk import Config,DynamicTopK,analyze_query,assess_evidence,next_k
from prepare_copy import integrate
from compare_results import summarize,pair_rows,selected_context
from run_retrieval import strip_added
from context_variants import first_occurrence_max10,recovered_nonterminate

ORIGINAL=(ROOT/'reference/efficientrag_retrieve.original.py').read_text()


def loop(source, labeler=None, filter_fn=None):
    fn=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=='efficient_rag')
    fn.returns=None
    for a in fn.args.args:a.annotation=None
    env={'MAX_ITER':4,'spacy':SimpleNamespace(load=lambda _:None),'tqdm_rich':lambda x:x,
         'CONTINUE_TAG':'<CONTINUE>','TERMINATE_TAG':'<TERMINATE>','FINISH_TAG':'<FINISH>',
         'DynamicTopK':DynamicTopK,'asdict':asdict,'time':time,
         'label_info':labeler or (lambda a,b,c,q,texts:(['one two three four five six']*len(texts),['<CONTINUE>']*len(texts))),
         'filter_query':filter_fn or (lambda a,b,c,q,infos:(' '.join(infos),q+' next'))}
    exec(compile(ast.Module(body=[fn],type_ignores=[]),'actual_loop','exec'),env)
    return env['efficient_rag']


class FakeRetriever:
    def __init__(self,empty=False):self.calls=[];self.empty=empty
    def search(self,query,top_k):
        self.calls.append((query,top_k))
        return [[] if self.empty else [{'id':f'q-{i:02d}','text':f'Document {i}','title':str(i)} for i in range(top_k)]]


def sample(q='Who wrote Hamlet?'):
    return {'id':'q','question':q,'answer':'hidden','decomposed_questions':{
        '0':{'positive_paragraph_idx':0,'positive_paragraph':'gold a'},
        '1':{'positive_paragraph_idx':1,'positive_paragraph':'gold b'}}}


class TestDynamic(unittest.TestCase):
    def test_complexity_levels(self):
        c=Config()
        questions=['Who wrote Hamlet?', 'Were Scott Derrickson and Ed Wood of the same nationality?',
            'Which author who wrote the novel that inspired a film was born earlier and received more awards than its director?']
        self.assertEqual([analyze_query(q,c)['selected_k'] for q in questions],[5,10,15])
        self.assertEqual(analyze_query('',c)['selected_k'],5)

    def test_config(self):
        for kw in [{'levels':[10,5,15]},{'levels':[5,5,15]},{'levels':[0,10,15]}, {'strong_tokens':0},{'high_score':1}]:
            with self.assertRaises(ValueError):Config(**kw)
        self.assertEqual(analyze_query('Short?',Config(levels=(3,6,9)))['selected_k'],3)

    def test_evidence_distinct(self):
        docs=[{'id':'a'},{'id':'a'},{'id':'b'},{'id':'c'}]
        e,seen=assess_evidence(docs,['<CONTINUE>']*3+['<TERMINATE>'],['one two','two three','four','ignored'],{'a'})
        self.assertEqual(e,{'returned_entries':4,'distinct_continue':2,'new_continue':1,'distinct_extracted_words':4})
        self.assertEqual(seen,{'a','b'})

    def test_strong_moderate_weak_stop(self):
        c=Config()
        cases=[({'distinct_continue':2,'new_continue':2,'distinct_extracted_words':6},5),
               ({'distinct_continue':2,'new_continue':1,'distinct_extracted_words':3},10),
               ({'distinct_continue':1,'new_continue':1,'distinct_extracted_words':1},15),
               ({'distinct_continue':0,'new_continue':0,'distinct_extracted_words':0},10)]
        for evidence,expected in cases:self.assertEqual(next_k(10,evidence,c)[0],expected)

    def test_boundaries(self):
        c=Config()
        strong={'distinct_continue':3,'new_continue':3,'distinct_extracted_words':8}
        weak={'distinct_continue':1,'new_continue':0,'distinct_extracted_words':0}
        self.assertEqual(next_k(5,strong,c)[0],5);self.assertEqual(next_k(15,weak,c)[0],15)
        for k in c.levels:
            self.assertIn(next_k(k,strong,c)[0],c.levels);self.assertIn(next_k(k,weak,c)[0],c.levels)
        with self.assertRaises(ValueError):next_k(7,strong,c)

    def test_fixed_exact_trace(self):
        for k in [5,10,15]:
            a,b=FakeRetriever(),FakeRetriever()
            before=list(loop(ORIGINAL)(None,None,a,None,[sample()],top_k=k))
            after=list(loop(integrate(ORIGINAL))(None,None,b,None,[sample()],top_k=k,topk_policy='fixed'))
            self.assertEqual([strip_added(r) for r in before],[strip_added(r) for r in after])
            self.assertEqual(a.calls,b.calls);self.assertEqual(len(b.calls),4)

    def test_original_stop_no_forced_expansion(self):
        def labels(a,b,c,q,texts):return ['']*len(texts),['<TERMINATE>']*len(texts)
        def forbidden(*args):raise AssertionError('Filter called after stop')
        ret=FakeRetriever();r=list(loop(integrate(ORIGINAL),labels,forbidden)(None,None,ret,None,[sample()],topk_policy='dynamic'))[0]
        self.assertEqual(len(ret.calls),1);self.assertFalse(r[0]['next_k_decision']['applied'])

    def test_empty_results_and_missing_scores(self):
        for empty in [True,False]:
            ret=FakeRetriever(empty)
            r=list(loop(integrate(ORIGINAL))(None,None,ret,None,[sample()],topk_policy='dynamic'))[0]
            if empty:self.assertEqual(len(ret.calls),1)
            else:self.assertEqual(len(ret.calls),4)

    def test_search_uses_selected_k(self):
        ret=FakeRetriever()
        r=list(loop(integrate(ORIGINAL))(None,None,ret,None,[sample()],topk_policy='dynamic'))[0]
        ks=[k for _,k in ret.calls]
        self.assertEqual(ks,[5,5,10,5]);self.assertEqual(ks,[r[i]['selected_k'] for i in range(4)])
        self.assertFalse(r[3]['next_k_decision']['applied'])

    def test_filter_empty_query_preserved(self):
        calls=[]
        def filt(*a):calls.append(1);return 'input',''
        ret=FakeRetriever()
        list(loop(integrate(ORIGINAL),filter_fn=filt)(None,None,ret,None,[sample()],topk_policy='dynamic'))
        self.assertEqual(len(calls),4);self.assertEqual(ret.calls[1][0],'')

    def test_annotation_invariance_and_reset(self):
        s=sample();other=copy.deepcopy(s);other.update(id='other',answer='different')
        other['decomposed_questions']['0']['positive_paragraph_idx']=99
        traces=[]
        for record in [s,other]:
            ret=FakeRetriever();list(loop(integrate(ORIGINAL))(None,None,ret,None,[record],topk_policy='dynamic'));traces.append(ret.calls)
        self.assertEqual(*traces)
        policy=DynamicTopK('dynamic');policy.start('Who?');policy.observe([{'id':'a'}],['<CONTINUE>'],['evidence'])
        policy.start('Who?');self.assertEqual(policy.seen_useful,set())

    def test_guarded_integration(self):
        with self.assertRaises(ValueError):integrate(ORIGINAL.replace('MAX_ITER = 4','MAX_ITER = 5'))
        with self.assertRaises(ValueError):integrate(ORIGINAL.replace('retriever.search(query, top_k=top_k)[0]','retriever.search(query)[0]'))
        with self.assertRaises(ValueError):integrate(integrate(ORIGINAL))
        # An existing helper modification is preserved by source integration.
        custom=ORIGINAL.replace('    return infos, labels','    # existing restored token reconstruction\n    return infos, labels')
        self.assertIn('# existing restored token reconstruction',integrate(custom))

    def test_comparison_final_vs_raw(self):
        r={'query':'q','answer':'a','oracle':['a','b'],'0':{'query':'q','filter_input':'','selected_k':5,
           'docs':[{'id':'a','text':'A','label':'<CONTINUE>'},{'id':'b','text':'B','label':'<CONTINUE>'}]}}
        raw,_=summarize([r]);self.assertEqual(raw['raw_gold_recall'],1);self.assertIsNone(raw['final_retained_gold_recall'])
        def selector(clean):
            self.assertNotIn('oracle',clean);self.assertNotIn('answer',clean)
            return clean['0']['docs'][:1]
        final,_=summarize([r],selector);self.assertEqual(final['final_retained_gold_recall'],0.5)
        self.assertEqual(final['questions_both_gold_retained'],0);self.assertEqual(final['questions_any_gold_retained'],1)

    def test_new_context_variant(self):
        docs=[{'id':str(i),'text':str(i),'label':'<CONTINUE>'} for i in range(15)]
        terminated={'id':'0','text':'0','label':'<TERMINATE>'}
        r={'0':{'docs':[terminated]+docs[:8]+[docs[1]]}, '1':{'docs':docs[4:]}}
        result=first_occurrence_max10(r)
        self.assertEqual([d['id'] for d in result],[str(i) for i in range(10)])
        # Recovered selector stops at the first absent round; retain that exact behavior.
        self.assertEqual(first_occurrence_max10({'1':{'docs':docs}}),[])
        # Text equality does not collapse distinct IDs in this explicitly ID-based variant.
        equal_text={'0':{'docs':[dict(d,text='same') for d in docs[:2]]}}
        self.assertEqual(len(first_occurrence_max10(equal_text)),2)
        spec=importlib.util.spec_from_file_location('recovered_qa',ROOT/'reference/ollama_efficientrag_qa.py')
        recovered=importlib.util.module_from_spec(spec);spec.loader.exec_module(recovered)
        self.assertEqual(recovered.selected_documents(r),recovered_nonterminate(r))

    def test_alignment_and_selector_validation(self):
        r={'query':'q','answer':'a','oracle':['a'],'0':{'query':'q','docs':[{'id':'a','text':'A','label':'<CONTINUE>'}]}}
        with self.assertRaises(ValueError):pair_rows([r],[dict(r,oracle=['b'])])
        with self.assertRaises(ValueError):pair_rows([r,r],[r,r])
        with self.assertRaises(ValueError):selected_context(r,lambda x:[{'id':'z','text':'fake'}])
        with self.assertRaises(ValueError):selected_context(r,lambda x:x['0']['docs']*2)
        merged=copy.deepcopy(r);merged['oracle']=['a','b'];merged['0']['docs'][0]['id']='a//b'
        m,_=summarize([merged],lambda x:x['0']['docs'],10);self.assertEqual(m['final_retained_gold_recall'],1)

if __name__=='__main__':unittest.main()
