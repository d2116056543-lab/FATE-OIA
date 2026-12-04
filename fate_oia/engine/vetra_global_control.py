import argparse,json
from pathlib import Path
import torch
from .vetra_probe_fit import Probe, data, features, metrics, cpu

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    root=parser.parse_args().root
    target=root/"global_controls.json"
    if target.exists():
        raise FileExistsError(target)
    bag=torch.load(root/"probe_locked.pt",weights_only=False,map_location="cuda")
    model=bag["nets"]["global"]
    factor=bag["config"]["scales"]["global"]
    result={}
    with torch.no_grad():
        calib=data(root,"train_calib")
        average=model(features(calib,"global")).mean(0,keepdim=True)
        del calib
        for split in ("train_audit","test"):
            t=data(root,split)
            actual=model(features(t,"global"))
            b=t["z"]-t["threshold"]
            a=cpu(t["base"]>=0)
            result[split]={}
            for name,v in (("real",actual),("donor",actual.roll(1,0)),("constant",average),
                           ("centered",actual-average)):
                result[split][name]=metrics(t,a,cpu(b+factor*v>=0))
    target.write_text(json.dumps(result,indent=2),encoding="utf-8")

if __name__=="__main__":
    main()
