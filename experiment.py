from pathlib import Path
import json, shutil, platform, subprocess, sys
import numpy as np
import cv2, torch, matplotlib.pyplot as plt
from ultralytics import YOLO
from prepare import COCO, NAMES
from metrics import evaluate

out = Path('results').resolve()
device = 0 if torch.cuda.is_available() else 'cpu'
size = 640

def annotate(img, boxes):
    img=img.copy()
    for row in boxes:
        x,y,r,s,k=map(int,row[:5])
        if len(row)>5 and row[5]<.25:
            continue
        label=NAMES[k]+(f' {row[5]:.2f}' if len(row)>5 else '')
        cv2.rectangle(img,(x,y),(r,s),(50,240,120),2)
        pos=(x,max(13,y-2))
        for c,b in [((0,0,0),3),((255,255,255),1)]:
            cv2.putText(img,label,pos,0,.42,c,b,cv2.LINE_AA)
    return img

def test(weights, name):
    model=YOLO(str(weights))
    files=sorted(Path('data/images/test').glob('*.jpg'))
    opts=dict(imgsz=size,rect=False,device=device,conf=.001,iou=.7,max_det=500,verbose=False,
              classes=COCO if name=='baseline' else None)
    model.predict(str(files[0]),**opts)
    samples=[]
    times=[]
    records={}
    for i,f in enumerate(files):
        im=cv2.imread(str(f))
        h,w=im.shape[:2]
        g=np.array([list(map(float,line.split())) for line in (Path('data/labels/test')/(f.stem+'.txt')).read_text().splitlines()]).reshape(-1,5)
        k,x,y,a,b=g.T
        gt=np.column_stack(((x-a/2)*w,(y-b/2)*h,(x+a/2)*w,(y+b/2)*h,k))
        res=model.predict(im,**opts)[0]
        times.append(res.speed['inference'])
        p=res.boxes.data.cpu().numpy()[:,[0,1,2,3,5,4]].copy()
        if name=='baseline':
            p[:,4]=[COCO.index(int(c)) for c in p[:,4]]
        records[f.name]=p.tolist()
        samples.append((p,gt))
        if i<5:
            for tag,boxes in [('truth',gt),(name,p)]:
                assert cv2.imwrite(str(out/f'{i+1}_{tag}.jpg'),annotate(im,boxes))
    (out/(name+'.json')).write_text(json.dumps(records))
    stats=evaluate(samples)
    stats.update(ms=float(np.mean(times)),FPS=1000/float(np.mean(times)))
    print(name,stats)
    return stats

def run():
    out.mkdir(exist_ok=False)
    (out/'environment.txt').write_text(platform.platform()+' '+sys.version+' '+(torch.cuda.get_device_name(0) if device==0 else 'CPU')+'\n'+subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True))
    base=test('yolov8n.pt','baseline')
    (out/'baseline_metrics.json').write_text(json.dumps(base,indent=2))
    model=YOLO('yolov8n.pt')
    model.train(data=str(Path('data/data.yaml').resolve()),epochs=10,batch=8,imgsz=size,optimizer='AdamW',lr0=.001,seed=375,device=device,workers=2,project=str(out),name='fit',plots=True,close_mosaic=2)
    best=Path(model.trainer.best)
    shutil.copy(best,out/'best.pt')
    tuned=test(out/'best.pt','tuned')
    import pandas as pd
    df=pd.DataFrame([base,tuned],index=['Baseline','Fine-tuned'])
    df.to_csv(out/'comparison.csv')
    ax=df[['precision','recall','AP50','AP50_95']].T.plot.bar(rot=0,ylim=(0,1.1),color=['#344766','#109480'])
    for bar in ax.containers:
        ax.bar_label(bar,fmt='%.3f')
    plt.tight_layout()
    plt.savefig(out/'comparison.png',dpi=180)

if __name__=='__main__':
    run()
