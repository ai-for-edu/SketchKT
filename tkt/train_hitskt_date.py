#!/usr/bin/env python3
"""Calendar-day adapter around pinned official HiTSKT; not a 10-hour reproduction."""
import os,sys,json,random,time,argparse,hashlib,copy
from pathlib import Path
os.environ.setdefault('OMP_NUM_THREADS','4');os.environ.setdefault('MKL_NUM_THREADS','4')
import numpy as np
import torch
from torch import nn
from sklearn.metrics import roc_auc_score,balanced_accuracy_score,accuracy_score,f1_score,log_loss
ROOT = Path(__file__).resolve().parents[1]
RUN = Path(os.environ.get("SKETCHKT_HITSKT_RUN_DIR", str(ROOT / "outputs/hitskt_date")))
VENDOR = Path(os.environ.get("SKETCHKT_HITSKT_VENDOR_DIR", str(ROOT / "third_party/HiTSKT")))
if str(VENDOR) not in sys.path:
    sys.path.insert(0, str(VENDOR))
from model_layers import HiTSKT
from torch.utils.data import Dataset, DataLoader
S, A = 8, 81
E = Path(os.environ.get("SKETCHKT_EXPORT_DIR", str(ROOT / "data/temporal_export")))
NQ = len(json.loads((E / "question_id_map.json").read_text())) + 3
NK = len(json.loads((E / "concept_id_map.json").read_text())) + 3
NNO = 85
EOSQ,SEOSQ=NQ-2,NQ-1; EOSK,SEOSK=NK-2,NK-1; EOSNO,SEOSNO=NNO-2,NNO-1

def read(split):return [json.loads(l) for l in (RUN/f'{split}_prepared.jsonl').open()]

def encode(row,ki):
 # Consumer always takes exactly history_len preceding records; mutations/appended future are ignored.
 n=row['history_len'];q=row['questions'][:n+1];k=row['concepts'][:n+1];y=row['responses'][:n];dates=row['dates'][:n+1];keys=row['image_keys'][:n];assert len(y)==n and len(keys)==n
 x=torch.zeros((S+1,6,A),dtype=torch.long);x[:,2]=2;x[:,5]=2;ix=torch.zeros((S+1,A),dtype=torch.long);qno=[];ct={}
 for a in q:ct[a]=ct.get(a,0)+1;qno.append(ct[a])
 groups=[]
 for i,date in enumerate(dates):
  if not groups or dates[groups[-1][0]]!=date:groups.append([])
  groups[-1].append(i)
 assert len(groups)<=S and len(q)<=A; past=groups[:-1]; current=groups[-1]
 for z,ids in enumerate(past):
  assert len(ids)<A
  for t,i in enumerate(ids):
   assert i<n;x[z,0,t]=q[i];x[z,1,t]=k[i];x[z,2,t]=y[i];x[z,3,t]=qno[i];ix[z,t]=ki.get(keys[i],0)
  x[z,0,-1]=EOSQ;x[z,1,-1]=EOSK;x[z,2,-1]=3;x[z,3,-1]=EOSNO
 # Session EOS is the sole nonpad session when all history belongs to target's day.
 x[S-1,0,:]=SEOSQ;x[S-1,1,:]=SEOSK;x[S-1,2,:]=4;x[S-1,3,:]=SEOSNO;x[S-1,0,-1]=EOSQ;x[S-1,1,-1]=EOSK;x[S-1,2,-1]=3;x[S-1,3,-1]=EOSNO
 for t,i in enumerate(current):
  x[S,0,t]=q[i];x[S,1,t]=k[i];x[S,3,t]=qno[i]
  # Target unshifted correctness is never included. PC receives previous correctness only.
  x[S,5,t]=5 if t==0 else y[current[t-1]]
  if t>0:ix[S,t]=ki.get(keys[current[t-1]],0)
 return x,ix,len(current)-1

class Data(Dataset):
 def __init__(self,rows,ki):
  self.rows=rows;self.x=[];self.ix=[];self.pos=[]
  for r in rows:
   x,ix,p=encode(r,ki);self.x.append(x);self.ix.append(ix);self.pos.append(p)
  self.x=torch.stack(self.x);self.ix=torch.stack(self.ix);self.pos=torch.tensor(self.pos);self.y=torch.tensor([r['label'] for r in rows],dtype=torch.float)
 def __len__(self):return len(self.rows)
 def __getitem__(self,i):return self.x[i],self.ix[i],self.pos[i],self.y[i],i

class DayHiTSKT(HiTSKT):
 def __init__(self,table,condition):
  super().__init__(embedding_size=128,d_model=128,d_inner=1024,n_layers=1,n_head=2,d_k=64,d_v=64,dropout=.1,action_position=A,session_position=S,n_type_problem=NQ,n_type_skill=NK,session_head=2,session_layer=1,n_type_qno=NNO)
  self.image_projection=nn.Linear(512,128,bias=False);self.register_buffer('image_table',table,persistent=False);self.condition=condition
  self.actionEncoder.correctness_emb.register_forward_hook(self.action_hook);self.PCEncoder.cor_pad_emb.register_forward_hook(self.pc_hook)
 def action_hook(self,module,inp,out):return out+self.image_projection(self.current_feats[:,:S])
 def pc_hook(self,module,inp,out):return out+self.image_projection(self.current_feats[:,S])
 def forward(self,x,ix,pos):
  if self.condition=='zero_sketch':self.current_feats=torch.zeros((*ix.shape,512),device=x.device)
  elif self.condition=='presence_only':self.current_feats=(ix>0).unsqueeze(-1).float().expand(*ix.shape,512)/(512**.5)
  else:self.current_feats=self.image_table[ix].float()
  p=super().forward(x,S,2,0,EOSK);return p[torch.arange(x.shape[0],device=x.device),pos]

def metric(y,p):
 y=np.asarray(y);p=np.asarray(p);return {'n':len(y),'auc':float(roc_auc_score(y,p)),'bacc':float(balanced_accuracy_score(y,p>=.5)),'accuracy':float(accuracy_score(y,p>=.5)),'f1':float(f1_score(y,p>=.5)),'bce':float(log_loss(y,p,labels=[0,1]))}

def evaluate(model,dl,device):
 model.eval(); probs=[];gold=[];ids=[]
 with torch.no_grad():
  for x,ix,pos,y,i in dl:
   p=model(x.to(device),ix.to(device),pos.to(device));probs.extend(p.cpu().tolist());gold.extend(y.tolist());ids.extend(i.tolist())
 return metric(gold,probs),probs,ids

def qa(model,table,ki,rows,device):
 model.eval();r=next(r for r in rows if len(set(r['dates']))>1);x,ix,pos=encode(r,ki)
 def pred(r):
  x,ix,pos=encode(r,ki)
  with torch.no_grad():return model(x[None].to(device),ix[None].to(device),torch.tensor([pos],device=device)).item()
 baseline=pred(r);mut=copy.deepcopy(r);mut['label']=1-r['label'];mut['responses'].append(1-r['label']);mut['image_keys'].append('TARGET_NEVER_LOOKED_UP');mut['questions'] += [NQ-3];mut['concepts'] += [NK-3];mut['dates'] += ['20990101'];a=pred(mut);assert baseline==a
 hist=copy.deepcopy(r);hist['responses'][0]=1-hist['responses'][0];b=pred(hist);assert abs(b-baseline)>1e-10
 padded=x.clone();padded[:S,4]=77 # unused upstream student-no column must be irrelevant
 with torch.no_grad():padpred=model(padded[None].to(device),ix[None].to(device),torch.tensor([pos],device=device)).item()
 assert baseline==padpred
 testcases=[]
 for ids in ([0],list(range(min(len(rows),10)))):
  for i in ids:
   v=pred(rows[i]);assert np.isfinite(v) and 0<=v<=1;testcases.append(v)
 # Source-code target field is pad, projection indices correspond only previous histories.
 assert (x[S,2]==2).all();assert ix[S,0]==0
 return {'target_label_and_target_sketch_and_appended_future_prediction_invariant':True,'same_prediction':baseline,'mutated_target_future_prediction':a,'changed_legal_history_prediction':b,'history_changes_prediction':True,'unused_padding_column_invariant':True,'finite_boundary_cases':len(testcases),'target_correctness_field_all_pad':True,'current_session_sketch_shift':True}

def main():
 a=argparse.ArgumentParser();a.add_argument('--condition',choices=['zero_sketch','presence_only','masked_sketch'],required=True);a.add_argument('--seed',type=int,required=True);a.add_argument('--smoke',action='store_true');a.add_argument('--epochs',type=int,default=50);args=a.parse_args();out=RUN/(('smoke_' if args.smoke else '')+f'{args.condition}_seed{args.seed}');out.mkdir(exist_ok=True)
 if (out/'final_report.json').exists() and not args.smoke:print('skip complete',flush=True);return
 random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed);torch.cuda.manual_seed_all(args.seed);torch.set_num_threads(4);device='cuda'
 c=torch.load(RUN/'selected_masked_embeddings.pt',map_location='cpu',weights_only=False);table=c['embeddings'];ki={k:i+1 for i,k in enumerate(c['keys'])};table=torch.cat([torch.zeros((1,512)),table.float()]).to(device)
 rows={s:read(s) for s in ('train','valid','test')};data={s:Data(rs[:128] if args.smoke else rs,ki) for s,rs in rows.items()};dl={s:DataLoader(d,batch_size=64,shuffle=(s=='train'),num_workers=0,generator=torch.Generator().manual_seed(args.seed)) for s,d in data.items()};model=DayHiTSKT(table,args.condition).to(device);q=qa(model,table,ki,rows['train'],device);(out/'leakage_qa.json').write_text(json.dumps(q,indent=2)+'\n')
 # hooks with zero features preserve official forward exactly (shared projection adds exactly zero).
 orig=HiTSKT(embedding_size=128,d_model=128,d_inner=1024,n_layers=1,n_head=2,d_k=64,d_v=64,dropout=.1,action_position=A,session_position=S,n_type_problem=NQ,n_type_skill=NK,session_head=2,session_layer=1,n_type_qno=NNO).to(device);orig.load_state_dict({k:v for k,v in model.state_dict().items() if k!='image_projection.weight'});orig.eval();x,ix,pos=encode(rows['train'][0],ki);model.eval();oldcond=model.condition;model.condition='zero_sketch'
 with torch.no_grad():
  aa=model(x[None].to(device),ix[None].to(device),torch.tensor([pos],device=device));bb=orig(x[None].to(device),S,2,0,EOSK)[0,pos];assert torch.allclose(aa[0],bb,atol=0,rtol=0)
 model.condition=oldcond;del orig;q['zero_branch_exact_upstream_forward_match']=True;(out/'leakage_qa.json').write_text(json.dumps(q,indent=2)+'\n');opt=torch.optim.Adam(model.parameters(),lr=5e-5,betas=(.9,.999),eps=1e-8);loss_fn=nn.BCELoss();best=-1;bad=0;bestepoch=0;start=time.time();history=[]
 for ep in range(1,(2 if args.smoke else args.epochs)+1):
  model.train();ls=[]
  for x,ix,pos,y,i in dl['train']:
   opt.zero_grad(set_to_none=True);p=model(x.to(device),ix.to(device),pos.to(device));loss=loss_fn(p,y.to(device));assert torch.isfinite(loss);loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step();ls.append(loss.item())
  valid,_,_=evaluate(model,dl['valid'],device);record={'epoch':ep,'train_bce':float(np.mean(ls)),'valid':valid,'elapsed_seconds':time.time()-start};history.append(record);print(json.dumps(record),flush=True);(out/'status.json').write_text(json.dumps({'state':'running','condition':args.condition,'seed':args.seed,**record},indent=2)+'\n')
  if valid['auc']>best+1e-8:best=valid['auc'];bad=0;bestepoch=ep;torch.save(model.state_dict(),out/'best_model.pt')
  else:bad+=1
  if bad>=8:break
 model.load_state_dict(torch.load(out/'best_model.pt',map_location=device,weights_only=True));v,vp,vi=evaluate(model,dl['valid'],device);t,tp,ti=evaluate(model,dl['test'],device)
 for split,pr,idx in [('valid',vp,vi),('test',tp,ti)]:
  with (out/f'{split}_predictions.jsonl').open('w') as f:
   for prob,i in zip(pr,idx):
    r=data[split].rows[i];f.write(json.dumps({k:r[k] for k in ('row_index','uid','target_interaction_id','label')}|{'probability':prob})+'\n')
 report={'model':'official HiTSKT with calendar-day input adapter and history-only sketch projection','upstream_commit':'6c930c5ce15bb9b63e303c0223ae5b75019f6ad1','condition':args.condition,'seed':args.seed,'best_epoch':bestepoch,'checkpoint_selection':'max validation AUC, 50-epoch maximum and patience8','validation':v,'test':t,'history':history,'parameter_count':sum(p.numel() for p in model.parameters()),'total_seconds':time.time()-start,'smoke':args.smoke,'leakage_qa':q};(out/'final_report.json').write_text(json.dumps(report,indent=2)+'\n');(out/'status.json').write_text(json.dumps({'state':'complete','seed':args.seed,'condition':args.condition})+'\n');print(json.dumps(report['test']),flush=True)
if __name__=='__main__':main()
