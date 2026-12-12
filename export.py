import zipfile,struct,json
z=zipfile.ZipFile('_busy-bunny-5/weights.pt')
def data(i):return z.read('bb5_learned_baked/data/'+str(i))
def floats(i):return [x[0] for x in struct.iter_unpack('<f',data(i))]
def limit(i):return sum(v<<j for j,v in enumerate(data(i)))
layers=[(floats(i),floats(i+3)) for i in range(4,7)]
table=[]
for k in range(512):
    x=[k>>i&1 for i in range(5)]+[0]*3+[k>>i&1 for i in range(5,9)]


    for w,b in layers:
        x=[max(0,bias+sum(a*c for a,c in zip(x,w[j*len(x):]))) for j,bias in enumerate(b)]
    table.append(sum((v>0)<<i for i,v in enumerate(x)))
open('controller.js','w').write('const controller='+json.dumps(table)+', stepLimit='+str(limit(11))+', spaceLimit='+str(limit(12)))
print(table[:8],table[-8:])
