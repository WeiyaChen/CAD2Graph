"""Offline example for the released prompt templates. Python 3.9+, no packages or network."""
import json,re
from pathlib import Path
HERE=Path(__file__).resolve().parent
def read(name):return json.loads((HERE/name).read_text(encoding='utf-8'))
def normalize(text):
    d=read('dictionary.json')
    index={key.strip().upper():v for key,v in d['mapping'].items()}
    return index.get(str(text).strip().upper())
def render(name,**inputs):
    spec=read('protocols.json')[name]
    def repl(m):
        key=m.group(1)
        value=inputs[key]
        if key in ['previous_json','error']:return str(value)
        if key=='ids':return json.dumps(sorted(value))
        if key=='allowed':return json.dumps({k:sorted(value[k]) for k in sorted(value)})
        return json.dumps(value,ensure_ascii=False,indent=2 if key=='texts' else None)
    return [{'role':m['role'],'content':re.sub(r'<<([a-z_]+)>>',repl,m['content'])} for m in spec['messages']]
if __name__=='__main__':
    assert normalize(' 主卧 ')=='Bedroom'
    assert normalize('bedroom')=='Bedroom'
    assert normalize('电井')=='EquipmentRoom'
    print(json.dumps(render('anchor_normalization',texts=['客房','1000 mm']),ensure_ascii=False,indent=2))
