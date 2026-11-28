import argparse
import hashlib
import math
from pathlib import Path
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from llm import BASE, SimpleDecoderLM, load_tokenizer, max_seq_len

class TextChunkDataset(Dataset):
    def __init__(self, ids, pad):
        self.ids, self.pad = ids, pad
        self.n = math.ceil((len(ids)-1)/max_seq_len)
    def __len__(self): return self.n
    def __getitem__(self, i):
        chunk = self.ids[i*max_seq_len:i*max_seq_len+max_seq_len+1]
        chunk = chunk + [self.pad]*(max_seq_len+1-len(chunk))
        return torch.tensor(chunk[:-1]), torch.tensor(chunk[1:])

def save(obj, path):
    tmp = path.with_suffix('.tmp')
    torch.save(obj, tmp)
    tmp.replace(path)

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--epochs', type=int, default=130)
    p.add_argument('--batch-size', type=int, default=16)
    p.add_argument('--accum', type=int, default=4)
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--patience', type=int, default=10)
    a = p.parse_args()
    if min(a.epochs,a.batch_size,a.accum,a.patience)<1 or a.lr<=0: p.error('Positive settings required')
    torch.manual_seed(42)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    amp = device.type == 'cuda'
    tok = load_tokenizer()
    pad, bos, eos = [tok.token_to_id(t) for t in ('[PAD]','[BOS]','[EOS]')]
    if None in (pad,bos,eos): raise ValueError('Use the new tokenizer')
    raw = (BASE/'book.txt').read_bytes()
    signature = hashlib.sha256(raw+(BASE/'book-tokenizer.json').read_bytes()).hexdigest()
    ids = tok.encode(raw.decode('utf-8')).ids
    if len(ids)<512: raise ValueError('Corpus too short for validation')
    if pad in ids: raise ValueError('Corpus contains reserved PAD token')
    cut = int(len(ids)*0.9)
    # Hold out contiguous text; no overlapping training/validation windows.
    train = DataLoader(TextChunkDataset([bos]+ids[:cut]+[eos],pad),batch_size=a.batch_size,shuffle=True)
    val = DataLoader(TextChunkDataset([bos]+ids[cut:]+[eos],pad),batch_size=a.batch_size)
    model = SimpleDecoderLM(tok.get_vocab_size()).to(device)
    opt = torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=.01)
    scaler = torch.amp.GradScaler('cuda',enabled=amp)
    criterion = nn.CrossEntropyLoss(ignore_index=pad,reduction='sum')
    total_steps = a.epochs*math.ceil(len(train)/a.accum)
    warmup = min(max(1,int(total_steps*.05)),total_steps)
    def factor(s):
        if s<warmup: return (s+1)/warmup
        progress=min(1,(s-warmup)/max(1,total_steps-warmup))
        return .1+.9*(1+math.cos(math.pi*progress))/2
    sched = torch.optim.lr_scheduler.LambdaLR(opt,factor)
    path=BASE/'training_checkpoint.pt'
    best_path=BASE/'model_weights.pt'
    start,best,bad=0,float('inf'),0
    if path.exists():
        c=torch.load(path,map_location='cpu',weights_only=True)
        #if c['signature']!=signature or c['settings']!=vars(a): raise ValueError('Resume requires identical corpus, tokenizer and settings')
        model.load_state_dict(c['model']); opt.load_state_dict(c['optimizer']); sched.load_state_dict(c['scheduler']); scaler.load_state_dict(c['scaler'])
        start,best,bad=c['epoch'],c['best'],c['bad']
        torch.set_rng_state(c['rng'])
        if amp and c['cuda_rng'] is not None: torch.cuda.set_rng_state_all(c['cuda_rng'])
    elif best_path.exists():
        raise ValueError('Existing weights without matching training checkpoint; move them first')
    print('Device:',device,'Parameters:',sum(p.numel() for p in model.parameters()))
    for epoch in range(start,a.epochs):
        if bad>=a.patience: break
        model.train(); opt.zero_grad(set_to_none=True)
        total=count=group_count=0
        for i,(x,y) in enumerate(train):
            n=int((y!=pad).sum()); x,y=x.to(device),y.to(device)
            with torch.amp.autocast(device.type,dtype=torch.float16,enabled=amp):
                z=model(x); loss=criterion(z.flatten(0,1),y.flatten())
            # Accumulate sums; normalize by actual valid token count at update.
            scaler.scale(loss / (a.batch_size*max_seq_len*a.accum)).backward()
            total+=loss.item(); count+=n; group_count+=n
            if (i+1)%a.accum==0 or i+1==len(train):
                scaler.unscale_(opt)
                for param in model.parameters():
                    if param.grad is not None: param.grad.mul_(a.batch_size*max_seq_len*a.accum/group_count)
                nn.utils.clip_grad_norm_(model.parameters(),1.0)
                old=scaler.get_scale(); scaler.step(opt); scaler.update()
                if scaler.get_scale()>=old: sched.step()
                opt.zero_grad(set_to_none=True); group_count=0
            del z,loss
        model.eval(); vt=vn=0
        with torch.inference_mode():
            for x,y in val:
                vn+=int((y!=pad).sum()); x,y=x.to(device),y.to(device)
                with torch.amp.autocast(device.type,dtype=torch.float16,enabled=amp):
                    z=model(x); vt+=criterion(z.flatten(0,1),y.flatten()).item()
                del z
        v=vt/vn
        if v<best:
            best,bad=v,0; save(model.state_dict(),best_path)
        else: bad+=1
        save(dict(model=model.state_dict(),optimizer=opt.state_dict(),scheduler=sched.state_dict(),scaler=scaler.state_dict(),epoch=epoch+1,best=best,bad=bad,signature=signature,settings=vars(a),rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all() if amp else None),path)
        print(f'Epoch {epoch+1}/{a.epochs} | train {total/count:.4f} | val {v:.4f} | best {best:.4f}',flush=True)
        if bad>=a.patience: print('Early stopping'); break

if __name__=='__main__': main()
