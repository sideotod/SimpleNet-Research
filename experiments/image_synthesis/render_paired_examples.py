"""Render the first two accepted train examples per category, without quality-based selection."""
from PIL import Image,ImageDraw,ImageFont,ImageChops
import json,sys,io,tarfile
from pathlib import Path
root,data=map(Path,sys.argv[1:3])
font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',20)
with tarfile.open(fileobj=sys.stdout.buffer,mode='w|gz') as tar:
 for page in range(3):
  im=Image.new('RGB',(1440,1900),'white'); pen=ImageDraw.Draw(im)
  for row,p in enumerate(sorted(root.glob('*/kept.json'))[page*5:page*5+5]):
   c=p.parent.name
   for col,k in enumerate(json.loads(p.read_text())[:2]):
    x,y=col*720,row*380
    pen.text((x+6,y+3),f"{c}  /  {k['file']}  /  {k['key']}",fill='black',font=font)
    a=[Image.open(f).convert('RGB').resize((512,512),Image.Resampling.LANCZOS) for f in [data/c/'train/good'/k['file']]+[p.parent/'main'/(k['key']+s+'.png') for s in 'ND']]
    b=k['box'];l,t=[min(368,max(0,(b[j]+b[j+2])//2-72)) for j in (0,1)]
    for j,img in enumerate(a+[ImageChops.difference(a[2],a[0]).point(lambda z:min(255,z*4))]):
     pos=x+6+j*176
     pen.text((pos,y+33),['X','N','D','4 |D - X|'][j],font=font,fill='black')
     im.paste(img.crop((l,t,l+144,t+144)).resize((171,171)),(pos,y+60))
     if not j: pen.rectangle((pos+(b[0]-l)*171//144,y+60+(b[1]-t)*171//144,pos+(b[2]-l)*171//144,y+60+(b[3]-t)*171//144),outline='orange',width=2)
    im.paste(a[0].resize((136,136)),(x+6,y+235))
    pen.rectangle(tuple((x+6 if j%2==0 else y+235)+v*136//512 for j,v in enumerate(b)),outline='orange',width=2)
    name=json.loads((p.parent/'types.json').read_text())[k['typ']]['name']
    import textwrap
    pen.text((x+162,y+255),'\n'.join(textwrap.wrap('Requested: '+name,42))+f"\nBox: {k['w']} px",font=font,fill='black')
  buf=io.BytesIO();im.save(buf,'JPEG',quality=94);h=tarfile.TarInfo(f'plate{page}.jpg');h.size=buf.tell();buf.seek(0);tar.addfile(h,buf)
