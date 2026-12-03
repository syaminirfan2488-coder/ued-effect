import sys, json
from ultralytics import YOLO
W='/tmp/claude-0/-home-user-ued-effect/39894a06-2d58-5baf-b8e5-ccd361b6db28/scratchpad'

for c in sys.argv[1:]:
    m=YOLO(W+'/models/yolo11m-pose.pt')
    out=[]
    for r in m.track(f'/home/user/ued-effect/source/{c}.mp4',stream=True,imgsz=960,persist=True,verbose=False,classes=[0],conf=0.3):
        fr=[]
        if r.boxes is not None and len(r.boxes):
            ids=r.boxes.id.tolist() if r.boxes.id is not None else [-1]*len(r.boxes)
            for i,(b,k,kc) in enumerate(zip(r.boxes.xyxy.tolist(),r.keypoints.xy.tolist(),r.keypoints.conf.tolist())):
                fr.append({'id':int(ids[i]),'box':[round(v,1) for v in b],'kp':[[round(x,1),round(y,1),round(cf,2)] for (x,y),cf in zip(k,kc)]})
        out.append(fr)
    json.dump(out,open(f'{W}/pose/{c}.json','w'))
    print('done',c,len(out),flush=True)
