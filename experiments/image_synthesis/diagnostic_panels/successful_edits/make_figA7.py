import json,os
from PIL import Image,ImageDraw,ImageFont
R=os.path.expanduser("~/Projects/SimpleNet_General15_1216/classes")
pick={"bottle":1,"cable":7,"capsule":2,"carpet":2,"grid":3,"hazelnut":4,"leather":0,"metal_nut":3,"pill":3,"screw":2,"tile":5,"toothbrush":4,"transistor":7,"wood":1,"zipper":"107_0"}
S=200; G=6; H=26; cols=5
try: f=ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",15)
except: f=ImageFont.load_default()
cls=sorted(pick); rows=(len(cls)+cols-1)//cols; cw=3*S+2*G+24
W=Image.new("RGB",(cols*cw,rows*(S+H+10)),"white"); d=ImageDraw.Draw(W); log=[]
for n,c in enumerate(cls):
    kept=json.load(open(f"{R}/{c}/kept.json")); types=json.load(open(f"{R}/{c}/types.json"))
    p=pick[c]; e=[k for k in kept if k["key"]==p][0] if isinstance(p,str) else kept[p]
    N=Image.open(f"{R}/{c}/main/{e['key']}N.png").convert("RGB"); D=Image.open(f"{R}/{c}/main/{e['key']}D.png").convert("RGB")
    x0,y0,x1,y1=e["box"]; m=(x1-x0); cx,cy=(x0+x1)/2,(y0+y1)/2; h=max(m,48)
    crop=D.crop((int(cx-h),int(cy-h),int(cx+h),int(cy+h))).resize((S,S),Image.NEAREST)
    sc=S/D.width; Dd=D.resize((S,S)); ImageDraw.Draw(Dd).rectangle([x0*sc,y0*sc,x1*sc,y1*sc],outline=(255,0,0),width=2)
    ox=(n%cols)*cw; oy=(n//cols)*(S+H+10)
    for k,im in enumerate([N.resize((S,S)),Dd,crop]): W.paste(im,(ox+k*(S+G),oy+H))
    t=types[e["typ"]]["name"]; d.text((ox,oy+4),f"{c}: {t}",fill="black",font=f); log.append((c,e["key"],t))
W.save("/tmp/cc_fig/figA7.png"); print(W.size); print(log)
