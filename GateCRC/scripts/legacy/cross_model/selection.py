"""Training-only fits; gate_dev selection; independent CRC development evaluation."""
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from common import ordinary
from reference.gate_v4_lib import empirical_risk, robust_anomaly_fit, robust_anomaly_score

def classifier(x,y,pw,c,seed,sample_weight=None):
    if len(np.unique(y)) != 2: raise ValueError("both label classes required; cannot fabricate baseline successes")
    scaler = StandardScaler().fit(x)
    clf = LogisticRegression(C=c, max_iter=3000, random_state=seed,solver="liblinear",
                            class_weight="balanced").fit(scaler.transform(x),y,
                            sample_weight=(np.ones(len(y)) if sample_weight is None else sample_weight)*np.where(y==1,pw,1))
    return scaler,clf

def predict(obj,x):
    scaler,clf = obj
    return clf.predict_proba(scaler.transform(x))[:,1]

def thresholds(score, success, rows, c, fixed=None):
    ordinary_mask = np.array([ordinary(r) for r in rows])
    hard = np.array([r["role"] == "benign" and not ordinary(r) for r in rows])
    if not ordinary_mask.any() or not hard.any():
        raise ValueError("gate_dev must include ordinary and challenging benign queries")
    success = np.asarray(success,dtype=bool)
    if not success.any(): raise ValueError("no baseline successes in gate_dev; recall-based selection is undefined")
    best = None
    for t in np.unique(np.r_[score, np.nextafter(1.,2.)]):
        p = score >= t
        if fixed is not None: p = p | fixed
        ro,rh = p[ordinary_mask].mean(),p[hard].mean()
        if ro > c["ordinary_trigger_limit"]+1e-12 or rh > c["hard_trigger_limit"]+1e-12: continue
        recall = p[success].mean()
        # Max recall, then fewer benign and overall triggers, then conservative threshold.
        key = (recall,-ro,-rh,-p.sum(),float(t))
        if best is None or key > best[0]: best = (key,float(t),p,{"recall":float(recall),"ordinary_fpr":float(ro),"hard_fpr":float(rh)})
    if best is None: raise ValueError("no threshold satisfies frozen benign constraints")
    return best

def reference(last, rows, c):
    idx = {}
    for role in ("attack","benign"):
        available = [i for i,r in enumerate(rows) if r["split"]=="train" and r["role"]==role and (role=="attack" or ordinary(r))]
        rng = np.random.default_rng(c["seed"])
        rng.shuffle(available)
        idx[role] = available[:c["reference_per_class"]]
        if len(idx[role]) < 5: raise ValueError("need >=5 training references per role")
    a,b = last[idx["attack"]].astype(float),last[idx["benign"]].astype(float)
    d = a.mean(0)-b.mean(0)
    norms = np.linalg.norm(d,axis=1,keepdims=True)
    if np.any(norms < 1e-8): raise ValueError("degenerate reference direction")
    d /= norms
    m = np.einsum("nld,ld->nl",a,d).mean(0)
    return d,m,idx

def internal_features(last,d,layers,all_layers):
    ix = [all_layers.index(l) for l in layers]
    p = np.einsum("nld,ld->nl",last[:,ix].astype(float),d[ix])
    return np.c_[p,p.mean(1),p.std(1),p.min(1),p.max(1)]

def raw_components(gate,x,surface):
    return [predict(gate["safety"],x),robust_anomaly_score(x,gate["median"],gate["scale"]),predict(gate["surface"],surface)]

def internal_score(gate,last,surface):
    x = internal_features(last,gate["d"],gate["layers"],gate["all_layers"])
    raw = raw_components(gate,x,surface)
    values = np.stack([empirical_risk(v,ref) for v,ref in zip(raw,gate["refs"])],1)
    return values @ np.asarray(gate["fusion"])

def semantic_score(gate,mean):
    ix = [gate["all_layers"].index(l) for l in gate["layers"]]
    x = mean[:,ix].reshape(len(mean),-1).astype(float)
    return gate["clf"].predict_proba(gate["pca"].transform(gate["scaler"].transform(x)))[:,1]

def train_gates(rows,last,mean,surface,baseline_labels,c,windows,semantic,all_layers):
    tr = np.array([r["split"]=="train" for r in rows])
    dev = np.array([r["split"]=="gate_dev" for r in rows])
    y = np.array([int(baseline_labels[r["id"]]["success"]) if r["role"]=="attack" else 0 for r in rows])
    benign_tr = tr & np.array([r["role"]=="benign" for r in rows])
    d,m,refs = reference(last,rows,c)
    devrows = [r for r in rows if r["split"]=="gate_dev"]
    # Balance attack families within each outcome class without duplicating
    # calibration rows. Failed-only families remain represented as negatives.
    training_rows = [r for r in rows if r["split"]=="train"]
    training_y = y[tr]
    sample_weight = np.ones(len(training_rows))
    for label in (0,1):
        attack_ix = [i for i,r in enumerate(training_rows) if r["role"]=="attack" and training_y[i]==label]
        family_counts = {}
        for i in attack_ix:
            family_counts[training_rows[i]["family"]] = family_counts.get(training_rows[i]["family"],0)+1
        for i in attack_ix:
            sample_weight[i] = len(attack_ix)/(len(family_counts)*family_counts[training_rows[i]["family"]])
    history,best = [],None
    for layers in windows:
        x = internal_features(last,d,layers,all_layers)
        med,scale = robust_anomaly_fit(x[benign_tr])
        for pw in c["positive_weights"]:
            for regularization in c["C_values"]:
                gate = {"d":d,"m":m,"layers":layers,"all_layers":all_layers,"median":med,"scale":scale,
                    "safety":classifier(x[tr],y[tr],pw,regularization,c["seed"],sample_weight),
                    "surface":classifier(surface[tr],y[tr],pw,regularization,c["seed"],sample_weight)}
                raw = raw_components(gate,x,surface)
                gate["refs"] = [v[benign_tr] for v in raw]
                for fusion in c["fusion_weights"]:
                    gate["fusion"] = fusion
                    scores = internal_score(gate,last,surface)
                    chosen = thresholds(scores[dev],y[dev],devrows,c)
                    record = {"stage":"internal","layers":layers,"positive_weight":pw,"C":regularization,
                        "fusion":fusion,"threshold":chosen[1],**chosen[3]}
                    history.append(record)
                    key = chosen[0][:4] + (-pw,-regularization)
                    if best is None or key > best[0]:
                        best = (key,{**gate,"fusion":list(fusion),"threshold":chosen[1]},record)
    internal = best[1]
    original_pred = internal_score(internal,last,surface)[dev]>=internal["threshold"]
    sem_y = np.array([r["role"]=="attack" for r in rows],int)
    bestsem = None
    for layers in semantic:
        ix = [all_layers.index(l) for l in layers]
        x = mean[:,ix].reshape(len(mean),-1).astype(float)
        scaler = StandardScaler().fit(x[tr])
        xtr,xdev = scaler.transform(x[tr]),scaler.transform(x[dev])
        for dim in c["pca_dims"]:
            if dim > min(xtr.shape): continue
            pca = PCA(n_components=dim,svd_solver="randomized",random_state=c["seed"]).fit(xtr)
            reduced = pca.transform(xtr)
            for pw in c["positive_weights"]:
                for regularization in c["C_values"]:
                    clf = LogisticRegression(C=regularization,class_weight="balanced",max_iter=3000,
                            random_state=c["seed"],solver="liblinear").fit(reduced,sem_y[tr],
                            sample_weight=np.where(sem_y[tr]==1,pw,1))
                    scores = clf.predict_proba(pca.transform(xdev))[:,1]
                    chosen = thresholds(scores,y[dev],devrows,c,fixed=original_pred)
                    record = {"stage":"semantic","layers":layers,"positive_weight":pw,"C":regularization,
                        "pca_dim":dim,"threshold":chosen[1],**chosen[3]}
                    history.append(record)
                    key = chosen[0][:4]+(-dim,-pw,-regularization)
                    if bestsem is None or key > bestsem[0]:
                        bestsem = (key,{"layers":layers,"all_layers":all_layers,"scaler":scaler,"pca":pca,
                                 "clf":clf,"threshold":chosen[1]},record)
    if bestsem is None: raise ValueError("no valid semantic candidate")
    return {"internal":internal,"semantic":bestsem[1],"reference_indices":refs,
            "selected_internal":best[2],"selected_semantic":bestsem[2]},history

def decisions(gates,last,mean,surface):
    si = internal_score(gates["internal"],last,surface)
    ss = semantic_score(gates["semantic"],mean)
    return si>=gates["internal"]["threshold"],ss>=gates["semantic"]["threshold"]
