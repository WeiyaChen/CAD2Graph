"""Build a data-free supplement. Export only fixed prompt text, parameters and dictionary."""
from prepare import *
import json,csv,shutil,zipfile,sys,subprocess,yaml,re
from src.spatial.classifiers.evidence_agent_v2 import SYSTEM_V2
from src.spatial.anchor_normalizer import request_for
from src.vlm.direct import SYSTEM_PROMPT,PROMPT_V2
from src.spatial.classifiers.normalizers import DictionaryTextLabelNormalizer
OUT=R/'release'
PRE=B/'full_evidence_20261214'
def add(p):return {'role':p[0],'content':p[1]}
def build():
    snippets={}
    for model in [F,Q]:
        snapshot=PRE/model/'CDT/code_snapshot'
        for f in ['evidence_agent.py','evidence_agent_v2.py','normalizers.py','committee_agent.py','prompts.py','full_evidence.py']:
            rel=Path('src/spatial/classifiers')/f
            assert sha(snapshot/rel)==sha(rel)
        rel=Path('src/spatial/anchor_normalizer.py')
        assert sha(ARCHIVE/model/'CDT/code_snapshot'/rel)==sha(rel)
        for file in [snapshot/'src/config/settings_v3.yaml',Path('src/config/settings_v3.yaml')]:
            cfg=yaml.safe_load(file.read_text('utf8'))['dataset']
            if 'settings' not in snippets:snippets['settings']=cfg
            for k in ['standard_space_types','text_dictionary_overrides']:assert cfg[k]==snippets['settings'][k]
    params=dict(temperature=.1,max_tokens=8192,response_format={'type':'json_object'},extra_body={'thinking':{'type':'disabled'}})
    records={}
    def put(k,stage,msgs,options=params,models=(F,Q)):
        records[k]=dict(stage=stage,models=list(models),parameters=options,messages=list(map(add,msgs)))
    for stage,tag,last,key,prefix in [('context','无标签空间：','03_review','review','工具证据：'),('committee','分歧目标：','03_decide','arbitration','工具返回：')]:
        for model in (F,Q):
            p=PRE/model/'CDT/traces/2suite (1)'/(stage+'_stage')
            req=read(p/(last+'_request.json'))
            assert all(req[k]==v for k,v in params.items())
            sysmsg,prompt,reply,follow=[row['content'] for row in req['messages']]
            assert sysmsg.startswith(SYSTEM_V2)
            header,rest=prompt.split(tag,1)
            ids,summary=rest.split('\n全图摘要：',1)
            question=header+tag+'<<ids>>\n全图摘要：<<summary>>'
            assert follow.startswith(prefix)
            values,end=json.JSONDecoder().raw_decode(follow[len(prefix):])
            tail=follow[len(prefix)+end:]
            assert tail.startswith('\n现在') and len(tail)<650
            final=prefix+'<<tools>>'+tail
            if model==F:
                initial=[('system',sysmsg),('user',question)]
                put(key+'_query','start',initial)
                put(key+'_decision','continue',initial+[('assistant','<<previous_json>>'),('user',final)])
            else:
                assert initial==[('system',sysmsg),('user',question)]
                assert final==records[key+'_decision']['messages'][-1]['content']
            snippets[model,key]=(req['messages'],dict(ids=json.loads(ids),summary=json.loads(summary),previous_json=reply,tools=values))
    for k,tail in [('review_query','。请修正完整查询JSON。'),('review_decision','。修复完整输出。各目标合法证据ID：<<allowed>>'),
                   ('arbitration_query','。修正完整JSON。'),('arbitration_decision','。修正完整decisions对象，合法目标：<<ids>>')]:
        put(k+'_repair','append to '+k,[('assistant','<<previous_json>>'),('user','<<error>>'+tail)])
    clean=request_for(F,['SYNTHETIC'])
    text=clean['messages'][1]['content'].replace(json.dumps(['SYNTHETIC'],indent=2),'<<texts>>')
    assert '<<texts>>' in text
    put('anchor_normalization','start',[('system',clean['messages'][0]['content']),('user',text)])
    direct=read(B/'direct_vlm_repaired'/('direct_'+Q)/'manifest.json')
    assert hashlib.sha256((SYSTEM_PROMPT+'\n'+PROMPT_V2).encode()).hexdigest()==direct['prompt_sha256']
    put('direct_vlm','attach image',[('system',SYSTEM_PROMPT),('user',PROMPT_V2)],dict(temperature=0,max_tokens=16384,
        response_format={'type':'json_object'},extra_body={'enable_thinking':False}),[Q])
    for model in (Q,'GLM-4.6V'):
        p=B/'fairness_20261221'/model/'protocol.json'
        if not p.exists():continue
        extra=read(p)
        put('direct_vlm_supplement_'+model,'attach image',[('system',extra['system']),('user',extra['prompt'])],
            {k:extra['params'][k] for k in ['temperature','max_tokens','response_format','extra_body']},[model])
    OUT.mkdir(parents=True,exist_ok=True)
    save(OUT/'protocols.json',records)
    d=DictionaryTextLabelNormalizer()
    assert len(d.mapping)==66
    meta=read(Path('data/v3/cad2graph_sagee_gtc.labels.json'))
    save(OUT/'dictionary.json',dict(mapping=d.mapping,trim=d.trim,case_insensitive=d.case_insensitive,
       allowed_labels=cfg['standard_space_types'],evaluation_labels=meta['classes'],evaluation_folding=meta['folding']))
    with (OUT/'dictionary.csv').open('w',encoding='utf-8-sig',newline='') as h:
        writer=csv.writer(h);writer.writerow(['input_text','normalized_label'])
        writer.writerows(d.mapping.items())
    shutil.copyfile(Path(__file__).with_name('render.py'),OUT/'render.py')
    import render
    render.HERE=OUT.resolve()
    for model in [F,Q]:
        for key in ['review','arbitration']:
            msgs,v=snippets[model,key]
            assert render.render(key+'_decision',**v)==msgs
        v=['示例文字','900 mm']
        assert render.render('anchor_normalization',texts=v)==request_for(model,v)['messages']
    lines=['# CAD2KG prompt templates','', 'The wording and language match the implementation. See README.md for variable definitions.','']
    for k,s in records.items():
        lines+=['## '+k,'',', '.join(s['models'])+' · '+s['stage'],'']
        for row in s['messages']:
            lines+=['### '+row['role'],'','```text',row['content'],'```','']
    (OUT/'prompts.md').write_text('\n'.join(lines),'utf8')
    (OUT/'README.md').write_text(Path(__file__).with_name('supplement.md').read_text('utf8'),'utf8')
    files=[OUT/f for f in ['prompts.md','protocols.json','dictionary.json','dictionary.csv','render.py','README.md']]
    for f in files:
        body=f.read_text('utf8')
        assert not re.search(r'(?i)api[_-]?key|bearer |sk-[a-z0-9]{15}|(?<![a-z])[A-Z]:[\\/]|\.svg|\.dxf|2suite|dong_1|@graph|[A-Za-z0-9+/]{175,}',body),f
    manifest=OUT/'SHA256SUMS.txt'
    manifest.write_text(''.join(sha(p)+'  '+p.name+'\n' for p in files),'utf8')
    archive=R/'CAD2KG_prompts_dictionary.zip'
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for p in files+[manifest]:z.write(p,p.name)
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        assert all(z.read(f.name)==f.read_bytes() for f in files+[manifest])
    print(len(records),'templates',len(d.mapping),'entries',sha(archive))
if __name__=='__main__':build()
