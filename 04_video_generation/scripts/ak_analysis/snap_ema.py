import torch,sys
ck=torch.load(sys.argv[1],map_location="cpu",weights_only=False)
print(list(ck.keys()), ck.get("step"), ck.get("samples_seen"))
o={"args":ck["args"],"net":{k:v.half() for k,v in ck["ema"].items()},"step":ck.get("step"),"samples_seen":ck.get("samples_seen")}
torch.save(o,sys.argv[2])
for p in sys.argv[3:]:
    c=torch.load(p,map_location="cpu",weights_only=False); print(p,c.get("step"),c.get("samples_seen"),[k for k in c if k not in("net",)][:6])
