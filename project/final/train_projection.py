from retrieval import *

def main():
    setup()
    data=Data()
    teacher=teacher_load(data)
    h,vec,valid,counts=build_bank(teacher,data)
    torch.save(dict(vec=vec,valid=valid,counts=counts),OUT/"bank.pt")
    search=Search(data,vec,valid)
    y=data.sets["train"][1]
    keep=valid[y]
    x=context(teacher,h[keep],data.codes[y[keep],0])
    target=vec[y[keep]]
    vh,vy,_=data.sets["valid"]
    vh=teacher.encode(vh)
    runs={}
    for n in (11,22,33):
        for mode in ("det","cvae"):
            seed(n)
            proj=Projector(mode)
            opt=torch.optim.AdamW(proj.parameters(),lr=.0015)
            key=f"{mode}_{n}"
            best=-1
            history=[]
            for ep in range(1,13):
                loss_sum=0.
                for ix in torch.randperm(len(x)).split(768):
                    loss=proj.loss(x[ix],target[ix],min(1.,ep/4))
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                    loss_sum+=float(loss.detach())*len(ix)
                entry=dict(epoch=ep,loss=loss_sum/len(x))
                if ep%4==0:
                    score=validation(teacher,search,proj,vh,vy,4 if mode=="cvae" else 1,0)
                    entry["val_recall300"]=score
                    if score>best:
                        best=score
                        torch.save(dict(epoch=ep,state=proj.state_dict()),OUT/f"{key}.pt")
                history.append(entry)
            record=dict(history=history)
            if mode=="det":
                proj.load_state_dict(torch.load(OUT/f"{key}.pt",weights_only=True)["state"])
                record["noise"]={}
                for s in (1,4,8):
                    vals={str(sigma):validation(teacher,search,proj,vh,vy,s,sigma) for sigma in (0,.02,.06,.15)}
                    record["noise"][str(s)]=dict(scores=vals,scale=float(max(vals,key=vals.get)))
            runs[key]=record
            save_json(OUT/"projection_history.json",runs)
            print(key,"validation best",best,flush=True)
if __name__=="__main__": main()
