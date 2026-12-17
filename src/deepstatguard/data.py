"""Screen split integrity. Absence of a flag is not absence of leakage."""
import numpy as np
import pandas as pd


def _rows(x):
    a=np.asarray(x)
    if a.ndim<2 or len(a)==0: raise ValueError('Features must have shape (n, ...) with n > 0')
    return pd.DataFrame(a.reshape(len(a),-1))


def _hashes(x):
    return pd.util.hash_pandas_object(x,index=False).to_numpy()


def _idset(x,n,name,unique=False):
    a=np.asarray(x)
    if a.ndim!=1 or len(a)!=n or pd.isna(a).any(): raise ValueError(f'{name} must be a nonmissing aligned vector')
    s=set(a.tolist())
    if unique and len(s)!=n: raise ValueError(f'{name} must be unique within its split')
    return s


def audit_data(y_test, *, X_train=None, X_test=None, y_train=None, train_ids=None,test_ids=None,train_groups=None,test_groups=None,train_times=None,test_times=None):
    n=len(y_test); findings=[]; details={'n_test':n,'n_train':None if y_train is None else len(y_train)}; blockers=[]
    def add(code,status,message,**extra): findings.append(dict(code=code,status=status,message=message,**extra))
    if X_train is not None:
        tr=_rows(X_train); nt=len(tr)
        if y_train is not None and len(y_train)!=nt: raise ValueError('X_train/y_train length mismatch')
        details['n_train']=nt
    else: tr=None; nt=details['n_train']
    te=_rows(X_test) if X_test is not None else None
    if te is not None and len(te)!=n: raise ValueError('X_test/y_test length mismatch')
    if tr is not None and te is not None:
        if np.asarray(X_train).shape[1:]!=np.asarray(X_test).shape[1:]: raise ValueError('Feature shapes differ')
        # Harmonize compatible numeric representations before hashing. Avoid
        # float conversion of large integers (precision loss) using exact Python
        # numeric equality; tuples also resolve hash collisions by equality.
        def rowkeys(frame):
            return [tuple(None if pd.isna(v) else v for v in row) for row in frame.itertuples(index=False,name=None)]
        h1=set(rowkeys(tr));h2=rowkeys(te); count=sum(row in h1 for row in h2)
        details['exact_feature_overlap_rows']=count
        add('exact_overlap','warning' if count else 'clear',f'{count} test rows match training feature rows; repeated feature patterns may be legitimate. Exact-row screening is not proof of leakage.')
        if count: blockers.append('Exact feature overlap requires resolution before IID inference.')
    else: add('exact_overlap','not_checked','Both feature splits are required.')
    for label,frame in [('train',tr),('test',te)]:
        if frame is not None:
            missing=int(frame.isna().sum().sum()); numeric=frame.select_dtypes(include='number').to_numpy(dtype=float); inf=int(np.isinf(numeric).sum()); dup=int(frame.duplicated().sum()); details[label+'_missing']=missing; details[label+'_infinite']=inf; details[label+'_duplicates']=dup
            add(label+'_quality','warning' if missing or inf or dup else 'clear',f'{missing} missing cells, {inf} infinite numeric cells, {dup} duplicate rows.')
            if label=='test' and dup: blockers.append('Duplicate test feature rows require independence review.')
    for name,left,right in [('id_overlap',train_ids,test_ids),('group_overlap',train_groups,test_groups)]:
        if left is None and right is None: add(name,'not_checked','No identifiers supplied.'); continue
        if left is None or right is None or nt is None: raise ValueError(f'{name}: both splits and training size required')
        a=_idset(left,nt,'train '+name,unique=name=='id_overlap'); b=_idset(right,n,'test '+name,unique=name=='id_overlap'); count=len(a & b)
        add(name,'warning' if count else 'clear',f'{count} identifiers shared across splits.',count=count)
        if count: blockers.append(name+' detected.')
        if name=='group_overlap' and len(b)<n: blockers.append('Repeated test groups require cluster-aware inference (not implemented).')
    if train_times is None and test_times is None: add('time_order','not_checked','No timestamps supplied.')
    else:
        if train_times is None or test_times is None or nt is None: raise ValueError('Both timestamp vectors and training size required')
        a=pd.to_datetime(train_times,utc=True); b=pd.to_datetime(test_times,utc=True)
        if len(a)!=nt or len(b)!=n or pd.isna(a).any() or pd.isna(b).any(): raise ValueError('Invalid timestamps')
        ok=bool(a.max()<b.min()); add('time_order','clear' if ok else 'warning','Training ends before test begins.' if ok else 'Training overlaps or follows the test period.')
        blockers.append('Timestamped evaluation needs a dependence-aware design; IID inference disabled.')
    add('pipeline_provenance','not_checked','Preprocessing fit, target leakage, near-duplicates and test-set reuse cannot be established from arrays alone.')
    return details,findings,blockers
