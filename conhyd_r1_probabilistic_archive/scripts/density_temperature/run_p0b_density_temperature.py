# -*- coding: utf-8 -*-
# -*- coding: utf-8 -*-
"""P0-B: 使用独立数据拟合混合分布离散度温度并评价可靠性。"""
from __future__ import annotations
import argparse, csv, hashlib, importlib.util, json, math, os, statistics, sys, time
from pathlib import Path
import numpy as np
import torch

SEEDS=(42,123,2024,2025,3407)
METHODS=("mlp_gmm","mlp_student_t","pi_mdfml")
N_CASES=800
CAL_PHYS_BASE=920000
TEST_PHYS_BASE=930000
N_TRAIN,N_VALIDATION,N_HIST_TEST=2000,400,400
ALPHAS=(0.50,0.80,0.90,0.95)
THRESHOLD_SAMPLES,IMPORTANCE_SAMPLES=65536,4096
TRAIN_STATS_CACHE={}


def sha256_file(path:Path)->str:
 h=hashlib.sha256()
 with path.open('rb') as f:
  for block in iter(lambda:f.read(1024*1024),b''): h.update(block)
 return h.hexdigest()


def atomic_json(path:Path,data:dict)->None:
 tmp=path.with_name(path.name+'.tmp')
 tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
 os.replace(tmp,path)


def load_backend(p0c_path:Path):
 spec=importlib.util.spec_from_file_location('p0c_backend',p0c_path)
 if spec is None or spec.loader is None: raise RuntimeError(f'无法加载P0-C源码：{p0c_path}')
 module=importlib.util.module_from_spec(spec); sys.modules[spec.name]=module; spec.loader.exec_module(module)
 return module


def generate_split(project_root:Path,seed:int,split:str)->dict:
 if split not in {'calibration','test'}: raise ValueError('split必须为calibration或test')
 if str(project_root) not in sys.path: sys.path.insert(0,str(project_root))
 from experiments.d4_data import generate_dataset_with_periods
 from data.generate_synthetic import generate_boundary_heads,generate_sources,kl_expand,simulate_concentration_head
 # 每个种子只重建一次训练段统计；校准集与测试集都不参与归一化拟合。
 cache_key=(str(project_root.resolve()),seed)
 if cache_key not in TRAIN_STATS_CACHE:
  base=generate_dataset_with_periods(n_train=N_TRAIN,n_validation=N_VALIDATION,n_test=N_HIST_TEST,
    seed=seed,source_distribution='mixed_balanced',test_source_distribution='outside_hotspots',
    source_normalization='train_zscore',n_stress_periods=8,verbose=False)
  TRAIN_STATS_CACHE[cache_key]={
   'conc_mean':float(base['conc_stats'][0]),'conc_std':float(base['conc_stats'][1]),
   'head_mean':float(base['head_stats'][0]),'head_std':float(base['head_stats'][1])}
 stats=TRAIN_STATS_CACHE[cache_key]
 conc_mean,conc_std=stats['conc_mean'],stats['conc_std']
 head_mean,head_std=stats['head_mean'],stats['head_std']
 physical_seed=(CAL_PHYS_BASE if split=='calibration' else TEST_PHYS_BASE)+seed
 conductivity,_=kl_expand(N_CASES,seed=physical_seed)
 boundary=generate_boundary_heads(N_CASES,seed=physical_seed)
 sources=generate_sources(N_CASES,seed=physical_seed+100003,distribution='outside_hotspots')
 raw_conc,raw_head=simulate_concentration_head(conductivity,boundary,sources,n_stress_periods=8,seed=physical_seed)
 concentration=np.sign(raw_conc)*(np.log1p(np.abs(raw_conc))-conc_mean)/conc_std
 head=(raw_head-head_mean)/head_std
 arrays={f'{split}_conc':np.asarray(concentration,dtype=np.float32),
         f'{split}_head':np.asarray(head,dtype=np.float32),
         f'{split}_source_m':np.asarray(sources,dtype=np.float32),
         f'{split}_sample_id':np.arange(N_CASES,dtype=np.int32),
         f'{split}_physical_seed':np.asarray([physical_seed],dtype=np.int64),
         f'{split}_source_seed':np.asarray([physical_seed+100003],dtype=np.int64),
         'normalization_conc_mean':np.asarray([conc_mean],dtype=np.float64),
         'normalization_conc_std':np.asarray([conc_std],dtype=np.float64),
         'normalization_head_mean':np.asarray([head_mean],dtype=np.float64),
         'normalization_head_std':np.asarray([head_std],dtype=np.float64)}
 if arrays[f'{split}_conc'].shape!=(N_CASES,8,10) or arrays[f'{split}_head'].shape!=(N_CASES,15,20) or arrays[f'{split}_source_m'].shape!=(N_CASES,4):
  raise ValueError(f'{split}数据形状异常')
 if not all(np.isfinite(a).all() for a in arrays.values()): raise FloatingPointError(f'{split}数据存在非有限值')
 return arrays


def save_split(path:Path,arrays:dict)->None:
 path.parent.mkdir(parents=True,exist_ok=True)
 tmp=path.with_name(path.stem+'.tmp.npz'); np.savez_compressed(tmp,**arrays); os.replace(tmp,path)


def load_split(path:Path,split:str):
 with np.load(path) as z:
  return (torch.from_numpy(np.asarray(z[f'{split}_conc'],dtype=np.float32)),
          torch.from_numpy(np.asarray(z[f'{split}_head'],dtype=np.float32)),
          np.asarray(z[f'{split}_source_m'],dtype=np.float64))


def temperature_nll(backend,params:dict,target_m:np.ndarray,temp:float)->float:
 if not math.isfinite(temp) or temp<=0: raise ValueError('温度必须为正且有限')
 scale=backend.SOURCE_SCALE_M.numpy()
 means=torch.as_tensor(params['means'],dtype=torch.float64)
 chol=torch.as_tensor(params['chol'],dtype=torch.float64)*math.sqrt(temp)
 logits=torch.as_tensor(params['logits'],dtype=torch.float64)
 target=torch.as_tensor(target_m/scale,dtype=torch.float64)
 logp=backend.symmetric_log_prob(target,means,chol,logits,params['family'])
 nll=-logp+math.log(backend.VOLUME_JACOBIAN_M4)
 if not bool(torch.isfinite(nll).all()): raise FloatingPointError('校准NLL出现非有限值')
 return float(nll.mean())


def fit_temperature(backend,params:dict,target_m:np.ndarray)->dict:
 # 先做对数网格全局定位，再在相邻温度范围用黄金分割细化。
 log_grid=np.linspace(-4.0,4.0,65)
 scores=[temperature_nll(backend,params,target_m,math.exp(float(x))) for x in log_grid]
 best=int(np.argmin(scores)); lo=float(log_grid[max(0,best-1)]); hi=float(log_grid[min(len(log_grid)-1,best+1)])
 ratio=(math.sqrt(5.0)-1.0)/2.0
 c=hi-ratio*(hi-lo); d=lo+ratio*(hi-lo)
 fc=temperature_nll(backend,params,target_m,math.exp(c)); fd=temperature_nll(backend,params,target_m,math.exp(d))
 for _ in range(36):
  if fc<=fd:
   hi,d,fd=d,c,fc; c=hi-ratio*(hi-lo); fc=temperature_nll(backend,params,target_m,math.exp(c))
  else:
   lo,c,fc=c,d,fd; d=lo+ratio*(hi-lo); fd=temperature_nll(backend,params,target_m,math.exp(d))
 candidates=[(float(scores[best]),float(log_grid[best])),(fc,c),(fd,d)]
 score,log_t=min(candidates,key=lambda x:x[0]); t=math.exp(log_t)
 return {'temperature':t,'calibration_nll_before':temperature_nll(backend,params,target_m,1.0),
         'calibration_nll_after':score,'grid_boundary_hit':best in (0,len(log_grid)-1),
         'grid_log_temperature_min':float(log_grid[0]),'grid_log_temperature_max':float(log_grid[-1])}


def predict(backend,project_root:Path,baseline_root:Path,method:str,seed:int,x:torch.Tensor,h:torch.Tensor):
 if method=='pi_mdfml':
  ckpt=project_root/'results'/'p3_d4c1_ckpt'/'B8'/f'pi_mdfml_seed{seed}.pt'
  modes={m:backend.predict_pi(project_root,ckpt,x,h,m) for m in ('known','unknown')}
  family='gaussian'; model_label='pi_mdfml_b8_symmetric'; ckpt_path=ckpt
 else:
  ckpt=baseline_root/'checkpoints'/method/f'seed_{seed}.pt'
  if not ckpt.is_file(): raise FileNotFoundError(f'缺少冻结基线权重：{ckpt}')
  payload=torch.load(ckpt,map_location='cpu',weights_only=False)
  if payload.get('status')!='completed' or int(payload.get('seed',-1))!=seed: raise ValueError(f'权重身份校验失败：{ckpt}')
  family=payload['family']; model_label=method
  network=backend.FlatMixtureNet(family).cpu(); network.load_state_dict(payload['model_state'],strict=True)
  modes={m:backend.predict_mlp(network,x,h,m) for m in ('known','unknown')}; ckpt_path=ckpt
 return family,model_label,modes,ckpt_path


def summarize_csv(run_root:Path)->None:
 metric_files=sorted((run_root/'metrics').glob('*.csv'))
 if len(metric_files)!=15: raise ValueError(f'需要15份正式逐案例CSV，当前{len(metric_files)}')
 per_seed={}
 for path in metric_files:
  with path.open(encoding='utf-8-sig',newline='') as f: rows=list(csv.DictReader(f))
  if len(rows)!=N_CASES*2*len(ALPHAS)*2: raise ValueError(f'{path.name}行数异常：{len(rows)}')
  key=None
  for r in rows:
   if r['model'].endswith('_temperature'):
    model,version=r['model'][:-12],'temperature'
   elif r['model'].endswith('_raw'):
    model,version=r['model'][:-4],'raw'
   else:
    raise ValueError(f"模型名缺少 raw/temperature 后缀：{r['model']}")
   group=(model,int(r['seed']),r['head'],version,float(r['alpha']))
   vals=per_seed.setdefault(group,[0,0.0,0.0,0])
   vals[0]+=int(r['target_covered'].strip().lower()=='true'); vals[1]+=float(r['nll_m_nat']); vals[2]+=float(r['volume_m4']); vals[3]+=1
 for group,vals in per_seed.items():
  n=vals[3]; per_seed[group]={'coverage':100*vals[0]/n,'nll':vals[1]/n,'volume_m4':vals[2]/n,'n_cases':N_CASES}
 out=[]
 for model in ('mlp_gmm','mlp_student_t','pi_mdfml_b8_symmetric'):
  for head in ('known','unknown'):
   for version in ('raw','temperature'):
    for alpha in ALPHAS:
     groups=[(model,s,head,version,alpha) for s in SEEDS]
     if not all(g in per_seed for g in groups): raise ValueError(f'汇总缺组：{model}/{head}/{version}/{alpha}')
     for metric in ('coverage','nll','volume_m4'):
      values=[per_seed[g][metric] for g in groups]
      out.append({'model':model,'head':head,'version':version,'alpha':alpha,'metric':metric,
                  'mean':statistics.mean(values),'sample_sd':statistics.stdev(values),'n_seeds':len(values)})
 with (run_root/'summary_by_seed.csv').open('w',encoding='utf-8-sig',newline='') as f:
  fields=['model','seed','head','version','alpha','coverage','nll','volume_m4','n_cases']
  w=csv.DictWriter(f,fieldnames=fields); w.writeheader()
  for (model,seed,head,version,alpha),values in sorted(per_seed.items()):
   w.writerow({'model':model,'seed':seed,'head':head,'version':version,'alpha':alpha,**values})
 with (run_root/'summary_mean_sd.csv').open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=['model','head','version','alpha','metric','mean','sample_sd','n_seeds']);w.writeheader();w.writerows(out)


def evaluate_seed(backend,project_root:Path,baseline_root:Path,run_root:Path,seed:int)->dict:
 cal_path=run_root/'data'/f'calibration_seed_{seed}.npz'; test_path=run_root/'data'/f'test_seed_{seed}.npz'
 xcal,hcal,ycal=load_split(cal_path,'calibration'); xtest,htest,ytest=load_split(test_path,'test')
 temp_rows=[]; metric_rows=[]; saved={'cal_target_m':ycal,'test_target_m':ytest}
 expected_outputs=[run_root/'metrics'/f'{m}_seed_{seed}.csv' for m in METHODS]
 expected_outputs += [run_root/'predictions'/f'{m}_seed_{seed}.npz' for m in METHODS]
 if any(path.exists() for path in expected_outputs):
  raise FileExistsError(f'seed {seed} 存在不完整或未登记的旧输出；为避免覆盖，停止并先核验文件')
 for method in METHODS:
  family,model_label,cal_params,ckpt=predict(backend,project_root,baseline_root,method,seed,xcal,hcal)
  _,_,test_params,_=predict(backend,project_root,baseline_root,method,seed,xtest,htest)
  ckpt_hash=sha256_file(ckpt)
  for head in ('known','unknown'):
   cal={**cal_params[head],'family':family}; test={**test_params[head],'family':family}
   fit=fit_temperature(backend,cal,ycal)
   fit_row={'method':model_label,'seed':seed,'head':head,'family':family,'checkpoint_sha256':ckpt_hash,**fit}
   temp_rows.append(fit_row)
   saved[f'{model_label}_{head}_cal_means']=cal['means'];saved[f'{model_label}_{head}_cal_chol']=cal['chol'];saved[f'{model_label}_{head}_cal_logits']=cal['logits']
   saved[f'{model_label}_{head}_test_means']=test['means'];saved[f'{model_label}_{head}_test_chol']=test['chol'];saved[f'{model_label}_{head}_test_logits']=test['logits']
   scaled_chol=np.asarray(test['chol'],dtype=np.float64)*math.sqrt(fit['temperature'])
   for version,chol in (('raw',test['chol']),('temperature',scaled_chol)):
    for sample_id in range(N_CASES):
     metric_rows.extend(backend.evaluate_distribution_one(
      test['means'][sample_id],chol[sample_id],test['logits'][sample_id],ytest[sample_id],family,
      (model_label,seed,head,sample_id,'p0b_shared_draws'),f'{model_label}_{version}',seed,head,sample_id))
  metric_path=run_root/'metrics'/f'{method}_seed_{seed}.csv'
  temp_metric=metric_path.with_name(metric_path.name+'.tmp')
  with temp_metric.open('w',encoding='utf-8-sig',newline='') as f:
   w=csv.DictWriter(f,fieldnames=list(metric_rows[0]));w.writeheader();w.writerows(metric_rows)
  os.replace(temp_metric,metric_path)
  # 每个模型单独保存预测，便于断点恢复和结果审计。
  prediction_path=run_root/'predictions'/f'{method}_seed_{seed}.npz'
  temp_prediction=prediction_path.with_name(prediction_path.stem+'.tmp.npz')
  with temp_prediction.open('wb') as f: np.savez_compressed(f,**saved)
  os.replace(temp_prediction,prediction_path)
  print(f'completed model={method} seed={seed}: two heads × raw/temperature',flush=True)
  # 每完成一个模型就清空该模型记录，避免CSV覆盖或跨模型行混淆。
  metric_rows=[];saved={'cal_target_m':ycal,'test_target_m':ytest}
 temp_path=run_root/'temperature_fit.csv'
 existing=[]
 if temp_path.exists():
  with temp_path.open(encoding='utf-8-sig',newline='') as f: existing=list(csv.DictReader(f))
 existing=[r for r in existing if int(r['seed'])!=seed]
 existing.extend(temp_rows)
 with temp_path.open('w',encoding='utf-8-sig',newline='') as f:
  fields=list(temp_rows[0]);w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(existing)
 return {'seed':seed,'status':'completed','temperature_fits':len(temp_rows),
         'calibration_sha256':sha256_file(cal_path),'test_sha256':sha256_file(test_path),
         'metrics_files':[sha256_file(run_root/'metrics'/f'{m}_seed_{seed}.csv') for m in METHODS],
         'prediction_files':[sha256_file(run_root/'predictions'/f'{m}_seed_{seed}.npz') for m in METHODS]}


def preflight(run_root:Path,seeds=SEEDS)->dict:
 records=[]
 for seed in seeds:
  cp=run_root/'data'/f'calibration_seed_{seed}.npz';tp=run_root/'data'/f'test_seed_{seed}.npz'
  if not cp.is_file() or not tp.is_file(): raise FileNotFoundError(f'seed {seed} calibration/test data missing')
  with np.load(cp) as c,np.load(tp) as t:
   cy=np.asarray(c['calibration_source_m']);ty=np.asarray(t['test_source_m'])
   cset={tuple(row.tolist()) for row in cy};tset={tuple(row.tolist()) for row in ty}
   if len(cset)!=N_CASES or len(tset)!=N_CASES or cset&tset: raise ValueError(f'seed {seed} source pair overlap/duplicates')
   for z,split in ((c,'calibration'),(t,'test')):
    for key in (f'{split}_conc',f'{split}_head',f'{split}_source_m'):
     if not np.isfinite(z[key]).all(): raise ValueError(f'nonfinite {seed}/{split}/{key}')
  records.append({'seed':seed,'n_calibration':N_CASES,'n_test':N_CASES,
    'unique_cal_pairs':len(cset),'unique_test_pairs':len(tset),'overlap':0,
    'calibration_sha256':sha256_file(cp),'test_sha256':sha256_file(tp)})
 payload={'status':'passed','seeds':records,'calibration_cases_per_seed':N_CASES,'test_cases_per_seed':N_CASES,
          'normalization':'D4-C1 train-only statistics reconstructed from original 2000/400/400 generator configuration'}
 atomic_json(run_root/'data_preflight.json',payload);return payload


def main():
 parser=argparse.ArgumentParser()
 parser.add_argument('--project-root',type=Path,default=Path(r'F:\backup_20261027\boundary_unknown'))
 parser.add_argument('--baseline-root',type=Path,default=Path(r'F:\PI-MDFML_research_workstream_B\P0C_公平概率基线_20261029_数据对齐修正'))
 parser.add_argument('--p0c-script',type=Path,default=Path(r'C:\Users\86166\Documents\Codex\2026-10-28\pi-mdfml-v15-a-b-3\work\run_p0c_fair_probabilistic_baselines.py'))
 parser.add_argument('--run-root',type=Path,default=Path(r'F:\PI-MDFML_research_workstream_B\P0B_density_temperature_20261029'))
 parser.add_argument('--stage',choices=('prepare','preflight','evaluate','summary','all'),default='all')
 parser.add_argument('--seeds',nargs='+',type=int,default=list(SEEDS))
 args=parser.parse_args()
 if len(set(args.seeds))!=len(args.seeds) or not set(args.seeds).issubset(SEEDS): raise ValueError(f'种子必须为{SEEDS}的无重复子集')
 args.run_root.mkdir(parents=True,exist_ok=True)
 for name in ('data','predictions','metrics','manifests'):(args.run_root/name).mkdir(exist_ok=True)
 backend=load_backend(args.p0c_script)
 torch.set_num_threads(1);torch.set_num_interop_threads(1)
 if str(args.project_root) not in sys.path:sys.path.insert(0,str(args.project_root))
 start=time.perf_counter(); run={'stage':args.stage,'seeds':args.seeds,'started_at':time.strftime('%Y-%m-%dT%H:%M:%S%z'),
   'models':list(METHODS),'calibration_n':N_CASES,'test_n':N_CASES,'threshold_samples':THRESHOLD_SAMPLES,
   'importance_samples':IMPORTANCE_SAMPLES,'temperature_protocol':'positive scalar T; component covariance/Student-t scale matrices multiplied by T; means and weights fixed; fit by symmetric metric NLL on calibration data only'}
 atomic_json(args.run_root/'protocol.json',run)
 if args.stage in ('prepare','all'):
  for seed in args.seeds:
   cal_path=args.run_root/'data'/f'calibration_seed_{seed}.npz'
   test_path=args.run_root/'data'/f'test_seed_{seed}.npz'
   if cal_path.exists() and test_path.exists():
    print(f'reused existing data seed={seed}',flush=True)
    continue
   if cal_path.exists() or test_path.exists():
    raise FileExistsError(f'seed {seed} 只有一份数据文件，拒绝覆盖或补齐')
   # stats generation call is deterministic and is only used for train-only normalization values.
   cal=generate_split(args.project_root,seed,'calibration');test=generate_split(args.project_root,seed,'test')
   save_split(cal_path,cal)
   save_split(test_path,test)
   print(f'prepared seed={seed}: cal/test={N_CASES}/{N_CASES}',flush=True)
 if args.stage in ('preflight','all'):
  result=preflight(args.run_root,args.seeds);print('preflight',result['status'],flush=True)
 if args.stage in ('evaluate','all'):
  preflight(args.run_root,args.seeds)
  for seed in args.seeds:
   manifest_path=args.run_root/'manifests'/f'evaluate_seed_{seed}.json'
   if manifest_path.exists():
    previous=json.loads(manifest_path.read_text(encoding='utf-8'))
    files=[args.run_root/'metrics'/f'{m}_seed_{seed}.csv' for m in METHODS]
    prediction_files=[args.run_root/'predictions'/f'{m}_seed_{seed}.npz' for m in METHODS]
    if (previous.get('status')!='completed' or any(not p.is_file() for p in files+prediction_files)
        or previous.get('calibration_sha256')!=sha256_file(args.run_root/'data'/f'calibration_seed_{seed}.npz')
        or previous.get('test_sha256')!=sha256_file(args.run_root/'data'/f'test_seed_{seed}.npz')
        or previous.get('metrics_files')!=[sha256_file(p) for p in files]):
     raise RuntimeError(f'seed {seed} 已有不完整完成清单，拒绝覆盖')
    if previous.get('prediction_files') is not None and previous['prediction_files']!=[sha256_file(p) for p in prediction_files]:
     raise RuntimeError(f'seed {seed} 预测文件哈希与完成清单不一致')
    print(f'skipped hash-verified seed={seed}',flush=True)
    continue
   result=evaluate_seed(backend,args.project_root,args.baseline_root,args.run_root,seed)
   atomic_json(manifest_path,result)
   print(f'evaluated seed={seed}: 3 models × 2 heads × raw/temp',flush=True)
  if set(args.seeds)==set(SEEDS):summarize_csv(args.run_root)
 if args.stage=='summary':summarize_csv(args.run_root)
 run['elapsed_seconds']=time.perf_counter()-start;run['completed_at']=time.strftime('%Y-%m-%dT%H:%M:%S%z')
 atomic_json(args.run_root/'protocol.json',run)
 print(json.dumps({'status':'completed','stage':args.stage,'elapsed_seconds':run['elapsed_seconds']},ensure_ascii=False))

if __name__=='__main__':main()

