from geometry import *
from inputs import ROOT as BASE
ROOT=B/'accuracy_plus5_20261221'
def restricted(n):
    d=load(n)
    return {k:d[k] for k in ['old','parts','pre','elems','notes','doors','walls','windows']}
def normalized(d):
    out=[]
    for k,pt,s in d['notes']:
        if re.search('电梯厅|前室|门厅|玄关',s):k='Corridor'
        elif re.fullmatch('强电|弱电|管道?井|暖井|水暖',s):k='EquipmentRoom'
        elif s=='花池':k='Garden'
        if k not in ('Unknown','Entrance'):out.append((k,Point(pt)))
    return out
