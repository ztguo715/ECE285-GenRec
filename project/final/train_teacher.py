from time import perf_counter
from common import *

def main():
    setup()
    seed(285)
    data=Data()
    save_json(OUT/"data_stats.json",data.stats())
    model=Teacher(data)
    opt=torch.optim.AdamW(model.parameters(),lr=.003)
    hist,y,_=data.sets["train"]
    vh,vy,_=data.sets["valid"]
    best=-1
    log=[]
    with torch.no_grad():
        assert model.beam(model.encode(vh[:4])).shape==(4,10)
        assert torch.isfinite(model.loss(hist[:16],y[:16]))
    print("smoke passed",data.stats(),flush=True)
    for ep in range(1,9):
        t=perf_counter()
        loss_sum=0.
        model.train()
        for ix in torch.randperm(len(y)).split(512):
            loss=model.loss(hist[ix],y[ix])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
            opt.step()
            loss_sum+=float(loss.detach())*len(ix)
        model.eval()
        with torch.no_grad():
            ranks=np.vstack([model.beam(model.encode(vh[j])) for j in chunks(len(vy),64)])
        r,n=rank_metrics(ranks,vy)
        line=dict(epoch=ep,loss=loss_sum/len(y),valid_recall10=r.mean(),valid_ndcg10=n.mean(),sec=perf_counter()-t)
        log.append(line)
        if n.mean()>best:
            best=n.mean()
            torch.save(dict(epoch=ep,state=model.state_dict()),OUT/"teacher.pt")
        save_json(OUT/"teacher_history.json",log)
        print(line,flush=True)
if __name__=="__main__":
    main()
