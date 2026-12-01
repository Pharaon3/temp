import argparse
import json
from pathlib import Path
import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader


class EventNet(nn.Module):
    def __init__(self, classes):
        super().__init__()
        layers = []
        for a, b in [(3,32),(32,64),(64,128),(128,128)]:
            layers += [nn.Conv2d(a,b,3,stride=2,padding=1), nn.ReLU()]
        self.spatial = nn.Sequential(*layers, nn.AdaptiveAvgPool2d((4,4)), nn.Flatten(), nn.Linear(2048,128), nn.ReLU())
        self.temporal = nn.Sequential(*[layer for d in (1,2,4,8) for layer in (nn.Conv1d(128,128,3,padding=d,dilation=d),nn.ReLU())])
        self.head = nn.Conv1d(128,classes,1)

    def forward(self, x):
        b,t,c,h,w = x.shape
        x = self.spatial(x.reshape(b*t,c,h,w)).reshape(b,t,128).transpose(1,2)
        return self.head(x + self.temporal(x)).transpose(1,2)


def read_video(path, fps, size):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f'Cannot open {path}')
    native = cap.get(cv2.CAP_PROP_FPS)
    if not np.isfinite(native) or native <= 0:
        cap.release(); raise ValueError(f'Invalid FPS: {path}')
    frames, times = [], []
    i, target = 0, 0.0
    while True:
        ok, frame = cap.read()
        if not ok: break
        time = i/native
        if time + 0.5/native >= target:
            frame = cv2.resize(frame,(size,size),interpolation=cv2.INTER_AREA)
            frames.append(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))
            times.append(time)
            target += 1/min(fps,native)
        i += 1
    cap.release()
    if not frames: raise ValueError(f'Empty video: {path}')
    return np.stack(frames), np.array(times)


def tensor(frames):
    return torch.from_numpy(frames.copy()).permute(0,3,1,2).float().div_(255)


class Clips(Dataset):
    def __init__(self, manifest, classes, fps, size, length):
        path = Path(manifest)
        self.videos, self.index = [], []
        self.length = length
        for item in json.loads(path.read_text()):
            video = item["video"]

            if not video.startswith(("http://", "https://")):
                video = str(path.parent / video)

            x, times = read_video(video, fps, size)
            y = np.zeros((len(x),len(classes)),np.float32)
            for event in item['events']:
                t = float(event['timestamp'])
                if not np.isfinite(t) or t < 0 or t > times[-1] + 1/fps:
                    raise ValueError(f'Event outside video: {event}')
                y[np.argmin(abs(times-t)),classes.index(event['type'])] = 1
            v = len(self.videos)
            self.videos.append((x,y))
            starts = list(range(0,max(1,len(x)-length+1),max(1,length//2)))
            starts.append(max(0,len(x)-length))
            self.index.extend((v,s) for s in sorted(set(starts)))
        if not self.index: raise ValueError('Empty training dataset')

    def __len__(self): return len(self.index)

    def __getitem__(self,i):
        v,s = self.index[i]
        x,y = self.videos[v]
        x,y = x[s:s+self.length],y[s:s+self.length]
        n = len(x)
        x = np.pad(x,((0,self.length-n),(0,0),(0,0),(0,0)),mode='edge')
        y = np.pad(y,((0,self.length-n),(0,0)))
        return tensor(x),torch.from_numpy(y),torch.arange(self.length)<n

@torch.inference_mode()
def predict(model,x,length,device):
    # Overlap windows and average probabilities, including edge frames.
    n = len(x)
    total = np.zeros((n,model.head.out_channels),np.float32)
    count = np.zeros((n,1),np.float32)
    starts = list(range(0,max(1,n-length+1),max(1,length//2)))+[max(0,n-length)]
    model.eval()
    for s in sorted(set(starts)):
        clip = x[s:s+length]
        p = model(tensor(clip).unsqueeze(0).to(device)).sigmoid()[0].cpu().numpy()
        total[s:s+len(clip)] += p
        count[s:s+len(clip)] += 1
    return total/count


def train(a,device):
    torch.manual_seed(42)
    classes = a.classes.split(',')
    ds = Clips(a.manifest,classes,a.fps,a.size,a.length)
    y = np.concatenate([v[1] for v in ds.videos])
    pos = y.sum(0)
    if (pos==0).any(): print('Warning: no positive examples for', [c for c,p in zip(classes,pos) if p==0])
    weights = torch.tensor(np.clip((len(y)-pos)/np.maximum(pos,1),1,100),device=device,dtype=torch.float32)
    model = EventNet(len(classes)).to(device)
    opt = torch.optim.Adam(model.parameters(),lr=a.lr)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=weights,reduction='none')
    loader = DataLoader(ds,batch_size=a.batch,shuffle=True)
    best = float('inf')
    for epoch in range(1,a.epochs+1):
        model.train(); total = 0
        for x,y,mask in loader:
            x,y,mask = x.to(device),y.to(device),mask.to(device)
            opt.zero_grad(set_to_none=True)
            loss = (loss_fn(model(x),y)*mask.unsqueeze(-1)).sum()/(mask.sum()*len(classes))
            loss.backward(); opt.step(); total += loss.item()
        avg = total/len(loader)
        if epoch==1 or epoch%10==0: print(f'Epoch {epoch}: loss={avg:.6f}',flush=True)
        if avg<best:
            best=avg
            torch.save(dict(model=model.state_dict(),classes=classes,fps=a.fps,size=a.size,length=a.length),a.output)
    print(f'Best training loss: {best:.6f}; checkpoint: {a.output}')


def infer(a,device):
    ck = torch.load(a.checkpoint,map_location=device,weights_only=True)
    model = EventNet(len(ck['classes'])).to(device)
    model.load_state_dict(ck['model'])
    x,times = read_video(a.video,ck['fps'],ck['size'])
    p = predict(model,x,ck['length'],device)
    events=[]
    for c,name in enumerate(ck['classes']):
        # Greedy temporal suppression, independently for each class.
        chosen=[]
        for i in np.argsort(-p[:,c]):
            if p[i,c]<a.threshold: break
            if any(abs(times[i]-times[j])<a.nms for j in chosen): continue
            chosen.append(i)
            events.append(dict(type=name,timestamp=round(float(times[i]),3),confidence=round(float(p[i,c]),6)))
    result = dict(events=sorted(events,key=lambda e:e['timestamp']))
    output=json.dumps(result,indent=2)
    if a.output: Path(a.output).write_text(output+'\n')
    else: print(output)


def main():
    parser=argparse.ArgumentParser()
    sub=parser.add_subparsers(dest='command',required=True)
    t=sub.add_parser('train')
    t.add_argument('--manifest',required=True); t.add_argument('--classes',default='pass,pass_received,shot,goal,foul,take_on,ball_out_of_play,interception,recovery,substitute,tackle,aerial_duel,save,clearance,block')
    t.add_argument('--fps',type=float,default=10); t.add_argument('--size',type=int,default=224)
    t.add_argument('--length',type=int,default=32); t.add_argument('--batch',type=int,default=2)
    t.add_argument('--epochs',type=int,default=200); t.add_argument('--lr',type=float,default=.001)
    t.add_argument('--output',default='model.pt')
    i=sub.add_parser('infer'); i.add_argument('--video',required=True); i.add_argument('--checkpoint',default='model.pt')
    i.add_argument('--threshold',type=float,default=.5); i.add_argument('--nms',type=float,default=.3); i.add_argument('--output')
    for s in (t,i): s.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    a=parser.parse_args(); device=torch.device(a.device)
    if a.command=='train': train(a,device)
    else: infer(a,device)

if __name__=='__main__': main()
