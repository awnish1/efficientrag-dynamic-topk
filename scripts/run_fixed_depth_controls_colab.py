"""Run fixed K=5 and K=15 in an already validated Colab session.

This script expects the existing notebook variables RUNS, COMMON, PACKAGE,
and ISOLATED to be defined. It writes only into a timestamped child of RUNS.
"""
from pathlib import Path
import json, subprocess, sys, hashlib, shutil, datetime
assert all(x in globals() for x in ['RUNS','COMMON','PACKAGE','ISOLATED']), 'Restore the existing notebook setup first.'
ref = json.loads((Path(RUNS)/'full/manifest.json').read_text())
assert ref['status']=='complete' and ref['questions']==100
stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
control_root = Path(RUNS)/('fixed_depth_controls_'+stamp)
control_root.mkdir()
for depth in (5,15):
    target=control_root/f'fixed_k{depth}'
    print('Starting fixed K=',depth,flush=True)
    subprocess.run(COMMON+['--topk_policy','fixed','--topk',str(depth),'--limit','100',
        '--suffix',f'fixed-k{depth}-control','--output-dir',str(target)],check=True)
    m=json.loads((target/'manifest.json').read_text())
    assert m['status']=='complete' and m['questions']==100
    assert m['arguments']['topk_policy']=='fixed' and m['arguments']['topk']==depth
    for key in ('hashes','source_hashes','question_ids','gpu','packages'):
        assert m[key]==ref[key], f'Mismatch in {key}; do not compare this run.'
    assert hashlib.sha256(Path(m['output']).read_bytes()).hexdigest()==m['output_sha256']
    subprocess.run([sys.executable,str(Path(PACKAGE)/'compare_results.py'),
        '--baseline',m['output'],'--baseline-k',str(depth),
        '--baseline-runtime-seconds',str(m['retrieval_runtime_seconds']),
        '--dynamic',ref['output'],'--dynamic-manifest',str(Path(RUNS)/'full/manifest.json'),
        '--context-selector',str(Path(PACKAGE)/'context_variants.py')+':first_occurrence_max10',
        '--output-dir',str(control_root/f'comparison_k{depth}')],check=True)
    print((control_root/f'comparison_k{depth}/comparison.csv').read_text())
# Save portable inputs for the unchanged paired Mac answer evaluator.
for depth in (5,15):
    pair=control_root/f'answer_inputs_k{depth}';pair.mkdir()
    m=json.loads((control_root/f'fixed_k{depth}/manifest.json').read_text())
    for name,manifest in [('fixed',m),('dynamic',ref)]:
        shutil.copy2(manifest['output'],pair/(name+'.jsonl'))
        (pair/(name+'_manifest.json')).write_text(json.dumps(manifest,indent=2))
archive=shutil.make_archive(str(control_root), 'zip', control_root)
print('Control outputs:', control_root)
print('Archive:', archive)
# In Colab, download manually with: from google.colab import files; files.download(archive)
