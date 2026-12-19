"""Record 18 seconds of actual inference from an authorized live stream."""
import argparse,time,threading
from pathlib import Path
import cv2
from ultralytics import YOLO
from experiment import annotate,device

def record(source):
    path=Path('results/demo.mp4')
    if path.exists():
        raise FileExistsError(path)
    model=YOLO('results/best.pt')
    cap=cv2.VideoCapture(int(source) if source.isdigit() else source)
    if not cap.isOpened():
        raise RuntimeError('Cannot open live source')
    latest=[]
    stop=threading.Event()
    def read():
        while not stop.is_set():
            ok,frame=cap.read()
            if not ok:
                break
            latest[:]=[(time.monotonic(),frame)]
    thread=threading.Thread(target=read,daemon=True)
    thread.start()
    frames=[]
    last=0
    start=None
    hits=0
    try:
        deadline=time.monotonic()+30
        while start is None or time.monotonic()-start<18:
            if time.monotonic()>deadline:
                raise RuntimeError('Live feed stalled')
            if not latest or latest[0][0]==last:
                time.sleep(.002)
                continue
            last,frame=latest[0]
            before=time.monotonic()
            r=model.predict(frame,imgsz=640,rect=False,device=device,verbose=False,conf=.25,iou=.7)[0]
            boxes=r.boxes.data.cpu().numpy()[:,[0,1,2,3,5,4]]
            img=annotate(frame,boxes)
            now=time.monotonic()
            if start is None:
                start=now
                deadline=start+22
            hits+=len(boxes)
            cv2.putText(img,f'YOLOv8n | {1/(now-before):.1f} FPS',(12,32),0,.8,(0,230,255),2)
            frames.append((now-start,cv2.imencode('.jpg',img)[1]))
    finally:
        stop.set()
        thread.join(2)
        if not thread.is_alive():
            cap.release()
    if not hits or len(frames)<2 or frames[-1][0]<17:
        raise RuntimeError('Insufficient live detections or duration')
    output=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'mp4v'),20,img.shape[1::-1])
    if not output.isOpened():
        raise RuntimeError('MP4 encoder unavailable')
    j=0
    for i in range(360):
        while j+1<len(frames) and frames[j+1][0]<=i/20:
            j+=1
        output.write(cv2.imdecode(frames[j][1],1))
    output.release()
    print(len(frames),'processed frames;',hits,'detections')

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('source')
    record(parser.parse_args().source)
