"""Convert extracted VisDrone DET folders to a common six-class task."""
import argparse, random, json
from pathlib import Path
from PIL import Image

NAMES = ['person','bicycle','car','motorcycle','bus','truck']
COCO = [0,1,2,3,5,7]
VIS = {1:0,2:0,3:1,4:2,10:3,9:4,6:5}

def prepare(raw, dest, limits):
    dest = dest.resolve()
    manifest = {}
    seen = set()
    for split, suffix, limit in zip(['train','val','test'], ['train','val','test-dev'], limits):
        root = next(raw.rglob('VisDrone2019-DET-'+suffix))
        files = sorted((root/'images').glob('*.jpg'))
        assert files and limit >= 0
        random.Random(375).shuffle(files)
        files = files[:limit or None]
        manifest[split] = [f.name for f in files]
        for kind in ['images','labels']:
            (dest/kind/split).mkdir(parents=True, exist_ok=True)
        for f in files:
            assert f.name not in seen, f
            seen.add(f.name)
            with Image.open(f) as im:
                w,h = im.size
            rows = []
            for line in (root/'annotations'/(f.stem+'.txt')).read_text().splitlines():
                x,y,a,b,score,k = map(int,line.split(',')[:6])
                if not score or k not in VIS:
                    continue
                r,s = min(w,x+a), min(h,y+b)
                x,y = max(0,x),max(0,y)
                if x<r and y<s:
                    rows.append(f'{VIS[k]} {(x+r)/(2*w):.8f} {(y+s)/(2*h):.8f} {(r-x)/w:.8f} {(s-y)/h:.8f}')
            (dest/'labels'/split/(f.stem+'.txt')).write_text('\n'.join(rows))
            (dest/'images'/split/f.name).write_bytes(f.read_bytes())
        assert set(manifest[split]) == {p.name for p in (dest/'images'/split).glob('*.jpg')}, 'Use a fresh destination'
    (dest/'manifest.json').write_text(json.dumps(manifest,indent=2))
    (dest/'data.yaml').write_text(json.dumps(dict(path=dest.as_posix(),train='images/train',val='images/val',test='images/test',names=NAMES)))
    print({s:len(v) for s,v in manifest.items()})

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--limits',type=int,nargs=3,default=[0,0,0])
    prepare(Path('raw'),Path('data'),p.parse_args().limits)
