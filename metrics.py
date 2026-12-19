"""Confidence-ranked, one-to-one matching per image and class."""
import numpy as np

def match(pred, gt, threshold=.5):
    # Rows are xyxy, class, confidence (confidence omitted for truth).
    ids = np.full(len(pred),-1,int)
    if not len(gt):
        return ids
    for i in np.argsort(-pred[:,5],kind='stable'):
        box = pred[i]
        inter = np.maximum(0,np.minimum(box[2:4],gt[:,2:4])-np.maximum(box[:2],gt[:,:2])).prod(1)
        union = np.prod(box[2:4]-box[:2])+np.prod(gt[:,2:4]-gt[:,:2],1)-inter
        iou = inter/np.maximum(union,1e-9)
        iou[gt[:,4]!=box[4]] = -1
        iou[ids[ids>=0]] = -1
        j = iou.argmax()
        if iou[j]>=threshold-1e-8:
            ids[i]=j
    return ids

def evaluate(samples):
    ap = []
    for k in range(6):
        pairs = [(p[p[:,4]==k],g[g[:,4]==k]) for p,g in samples]
        n = sum(len(g) for p,g in pairs)
        if not n:
            continue
        rank = np.argsort(-np.concatenate([p[:,5] for p,g in pairs]),kind='stable')
        scores = []
        for t in np.linspace(.5,.95,10):
            hits = np.concatenate([match(p,g,t)>=0 for p,g in pairs])[rank].cumsum()
            prec = hits/np.arange(1,len(hits)+1)
            scores.append(np.mean([prec[hits/n>=r-1e-9].max(initial=0.) for r in np.linspace(0,1,101)]))
        ap.append(scores)
    if not ap:
        raise ValueError('No ground truth')
    tp=fp=total=small=found=dense=det=0
    conf=[]
    for pred,g in samples:
        p = pred[pred[:,5]>=.25]
        ids = match(p,g)
        good = ids[ids>=0]
        tp += len(good)
        fp += len(p)-len(good)
        total += len(g)
        mask = (g[:,2:4]-g[:,:2]).prod(1)<32**2
        small += int(mask.sum())
        found += int(mask[good].sum())
        if len(g)>=30:
            dense += len(g)
            det += len(good)
        conf.extend(p[ids>=0,5].tolist())
    return dict(precision=tp/max(1,tp+fp),recall=tp/total,AP50=float(np.mean(np.array(ap)[:,0])),
                AP50_95=float(np.mean(ap)),TP=tp,FP=fp,FN=total-tp,small_n=small,
                small_recall=found/small if small else None,crowded_n=dense,
                crowded_recall=det/dense if dense else None,mean_TP_conf=float(np.mean(conf)) if conf else None)
