import sys as _bootstrap_sys
from pathlib import Path as _bootstrap_path
_bootstrap_root = str(_bootstrap_path(__file__).resolve().parents[1])
if _bootstrap_root not in _bootstrap_sys.path:
    _bootstrap_sys.path.insert(0, _bootstrap_root)
import json, sqlite3
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from backend.config import DATA_ROOT, Settings, ROOT
from backend.audio_index import transcribe, audio_state, speech_findings
from backend.context import read_speech
from backend.store import Store
from backend.reasoner import conforms
from backend.multimodal import enrich_episode

path=DATA_ROOT / "phase3/original.sqlite3"
sid=json.loads((path.parent/'pilot-source.json').read_text())['source_id']
base=Path.home()/'.cache/huggingface/hub/models--Systran--faster-whisper-small/snapshots/536b0662742c02347bc0e980a01041f333bce120'
class Synthetic:
    def infer(self, source, prompt, schema, **kwargs):
        assert kwargs['transcript'] and 'Please close the window' in prompt
        empty={'text':'','refs':[]}
        result=dict(title='Window discussion', activity={'text':'A person approaches the window.','refs':['V1']},
                    discussion={'text':'Someone asks to close the window.','refs':['S1']},
                    objectives=[{'text':'Close the window.','refs':['S1']}],reactions=[],events=[],outcomes=[],
                    uncertainty='The window closing was not observed.')
        assert conforms(result,schema)
        return result
with TemporaryDirectory(dir=DATA_ROOT,prefix='audio-smoke-') as temp:
    dest=Path(temp)/'copy.sqlite3'
    src=sqlite3.connect(path.as_uri()+'?mode=ro',uri=True); out=sqlite3.connect(dest)
    src.backup(out); src.close(); out.close()
    store=Store(dest)
    source=store.source(sid)
    settings=Settings(database=dest,whisper=base,auto_index=False)
    before=len(store.observations(sid))
    t=perf_counter()
    transcribe(store,source,settings,lambda:False,limit=30)
    state=audio_state(store,store.source(sid))
    with store.connect() as db:
        sample=db.execute('SELECT text FROM transcript WHERE source=? ORDER BY LENGTH(text) DESC LIMIT 1',(sid,)).fetchone()
        result=speech_findings(db,sid,sample[0]) if sample else []
        vectors=db.execute('SELECT COUNT(*) FROM transcript_embedding').fetchone()[0]
    speech=read_speech(store,sid,0,30_000_000)
    assert len(store.observations(sid))==before==135
    print(json.dumps(dict(wall_s=round(perf_counter()-t,3),track_ids=[x['index'] for x in state['tracks']],
       checkpoint=[{k:x[k] for k in ('track','status','details')} for x in state['checkpoints']],
       transcripts=state['transcript_segments'],embeddings=vectors,search_hits=len(result),overlapping_first_window=len(speech))),
       flush=True)
    synthetic_obs=dict(id='visual-1',start=0,end=30_000_000,body=dict(environment='Room',visible_entities=['person'],
        activities=['approaching window'],events=[],state_changes=[],progression='A person approaches a window.',
        uncertainty='Closure not seen.',evidence=[]))
    episode=enrich_episode(Synthetic(),{},[synthetic_obs],[dict(id='speech-1',start=1_000_000,end=2_000_000,
                                                          track=2,text='Please close the window')])
    assert episode['objectives'][0]['references'][0]['kind']=='speech' and not episode['outcomes']
    silent=source|dict(streams=json.dumps([r for r in json.loads(source['streams']) if r['codec_type']!='audio']))
    transcribe(store,silent,settings,lambda:False,limit=30)
    assert store.source(sid)['audio_status']=='silent' and len(store.observations(sid))==135
    print('Synthetic reference validation and no-audio behavior passed.')
