"""One text-only provider check with invented speech and visual descriptions."""
import sys as _bootstrap_sys
from pathlib import Path as _bootstrap_path
_bootstrap_root = str(_bootstrap_path(__file__).resolve().parents[1])
if _bootstrap_root not in _bootstrap_sys.path:
    _bootstrap_sys.path.insert(0, _bootstrap_root)
from dataclasses import replace
import json
import sys
import httpx
from pathlib import Path
from tempfile import TemporaryDirectory
from backend.config import DATA_ROOT, ROOT, Settings
from backend.multimodal import enrich_episode
from backend.reasoner import Reasoner
from backend.store import Store

with TemporaryDirectory(dir=DATA_ROOT,prefix='synthetic-fusion-') as work:
    replay = len(sys.argv) == 2
    configured = (Settings(provider="deepseek", reasoner_url="https://api.deepseek.com",
                           reasoner_model="deepseek-flash", api_key="offline-synthetic",
                           timeout=20) if replay else Settings.environment())
    settings=replace(configured,database=Path(work)/'synthetic.sqlite',timeout=20,auto_index=False)
    assert settings.provider=='deepseek'
    store=Store(settings.database)
    source=dict(id='synthetic',fingerprint='synthetic')
    with store.connect() as db:
        db.execute("""INSERT INTO source(id,path,fingerprint,size,mtime_ns,origin,duration,streams,video_stream,
                   visual_version,encoder) VALUES ('synthetic','synthetic','synthetic',0,0,0,30000000,'[]',0,'test','test')""")
        db.executemany('INSERT INTO consent VALUES (?,?,?,?)', [
            ('synthetic','synthetic',settings.model_scope,'["context"]'),
            ('synthetic','synthetic',settings.model_scope+'/speech','["transcripts"]')])
    reasoner=Reasoner(settings,store)
    if replay:
        captured = json.loads(Path(sys.argv[1]).read_text().splitlines()[0])
        def offline(request):
            payload = json.loads(request.content)
            assert all(part["type"] == "text" for message in payload["messages"]
                       if isinstance(message["content"], list) for part in message["content"])
            return httpx.Response(200, json={"usage":captured["usage"], "choices":[
                {"message":{"content":captured["answer"]}, "finish_reason":"stop"}]})
        reasoner._client.close()
        reasoner._client = httpx.Client(transport=httpx.MockTransport(offline))
    try:
        def capture(response):
            response.read()
            payload = response.json()
            sent = json.loads(response.request.content)
            assert response.request.url.host == "api.deepseek.com"
            assert sent["model"] == "deepseek-flash" and sent["thinking"]["type"] == "disabled"
            assert "tools" not in sent and "tool_choice" not in sent
            print(json.dumps(dict(http=response.status_code, usage=payload.get("usage"),
                answer=(payload.get("choices") or [{}])[0].get("message", {}).get("content"))), flush=True)
        reasoner._client.event_hooks = {"response": [capture]}
        visual=dict(id='visual-synthetic',start=0,end=30_000_000,body=dict(environment='Test room',
            visible_entities=['person','open window'],activities=['person approaches the open window'],events=[],
            state_changes=[],progression='A person approaches an open window. It stays open.',
            uncertainty='Identity unknown.',evidence=[]))
        speech=dict(id='speech-synthetic',track=2,start=1_000_000,end=2_000_000,text='Please close the window.')
        result=enrich_episode(reasoner,source,[visual],[speech])
        assert result['discussion']['references'][0]['kind'] == 'speech'
        assert result['objectives'][0]['references'][0]['kind'] == 'speech'
        for outcome in result['outcomes']:
            assert all(ref['kind'] == 'visual' for ref in outcome['references'])
            assert 'open' in outcome['text'].lower(), outcome
        if replay:
            source["context_version"] = "synthetic-version"
            store.save_multimodal(source, {"episodes":[result], "complete":False})
            saved = store.multimodal(source["id"], source["context_version"])
            assert saved["episodes"][0]["objectives"][0]["references"][0]["id"] == "speech-synthetic"
            with store.connect() as db:
                db.execute("DELETE FROM consent WHERE scope=?", (settings.model_scope + "/speech",))
            from backend.config import ConfigurationError
            try:
                reasoner.authorize(source, {"context", "transcripts"})
            except ConfigurationError:
                pass
            else:
                raise AssertionError("Transcript sharing survived revocation.")
        print(json.dumps(dict(title=result['title'],discussion=result['discussion']['text'],
                              objective=result['objectives'][0]['text'],outcomes=result['outcomes'],
                              replay=replay, elapsed_seconds=result['elapsed_seconds'],
                              calls=result['processing']['model_calls'])))
    finally:
        reasoner.close()
