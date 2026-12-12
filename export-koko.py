
import zipfile,pickletools,json,pathlib
z=zipfile.ZipFile('Koko,Natsu/koko_last.pt')
d=z.read(z.namelist()[0])
v=[a for o,a,p in pickletools.genops(d) if p>5570 and o.name=='BINUNICODE'][1:4097]
assert v[0]=='<pad>' and len(v)==4096
import base64
data=b''.join(z.read('koko_ep04.pt/data/'+str(i)) for i in range(3))
assert len(set(v))==4096 and all(len(c)==1 for c in v[4:])
pathlib.Path('koko-data.js').write_text('const kokoData='+json.dumps([v,base64.b64encode(data).decode()]),encoding='utf8')
