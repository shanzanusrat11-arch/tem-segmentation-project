"""Binary segmentation evaluation metrics."""
import numpy as np

def metrics(pred,true):
    p=pred.astype(bool).reshape(len(pred),-1); t=true.astype(bool).reshape(len(true),-1)
    inter=(p&t).sum(1); ps=p.sum(1); ts=t.sum(1)
    dice=np.where(ps+ts>0,2*inter/np.maximum(ps+ts,1),1.)
    iou=np.where(ps+ts-inter>0,inter/np.maximum(ps+ts-inter,1),1.)
    return {'dice':float(dice.mean()),'iou':float(iou.mean())}
