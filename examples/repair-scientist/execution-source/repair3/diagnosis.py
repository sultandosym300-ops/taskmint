"""Observable evidence for nine competing hypotheses, never sealed defect labels."""
from time import monotonic, process_time

import numpy as np
from scipy.stats import ks_2samp
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_predict

from research.evaluation import diagnose, loss

HYPOTHESES = ("label_noise","class_imbalance","overfitting","underfitting","distribution_shift",
              "missing_features","poor_calibration","optimization","data_leakage")
REPAIRS = {"label_noise":["oof_filter","robust"],"class_imbalance":["balance"],
           "overfitting":["regularize"],"underfitting":["capacity"],
           "distribution_shift":["covariate_weight"],"missing_features":["request_measurement"],
           "poor_calibration":["calibrate"],"optimization":["learning_rate"],
           "data_leakage":["drop_unavailable","repair_preprocessing"]}


def investigate(observed, model, seed, learning_curve=None):
    started,cpu = monotonic(),process_time()
    data=observed.data
    metric="mae" if data.task=="regression" else "log_loss"
    train_prediction,val_prediction=model.predict(data.x),model.predict(data.validation_x)
    train_loss=loss(data.y,train_prediction,metric)
    val_loss=loss(data.validation_y,val_prediction,metric)
    metrics=diagnose(data.validation_y,val_prediction,data.task)
    constant=(np.full(len(data.y),np.mean(data.y)) if data.task=="regression"
              else np.tile(np.bincount(data.y.astype(int),minlength=data.classes)/len(data.y),(len(data.y),1)))
    constant_loss=loss(data.y,constant,metric)
    if data.task=="classification":
        counts=np.bincount(data.y.astype(int),minlength=data.classes)
        folds=min(3,int(counts.min()))
        splitter=StratifiedKFold(folds,shuffle=True,random_state=seed) if folds>=2 else None
        learner=LogisticRegression(max_iter=150,C=1.,random_state=seed)
    else:
        counts=np.array([len(data.y)])
        splitter=KFold(3,shuffle=True,random_state=seed)
        learner=Ridge(alpha=1.)
    if splitter is not None:
        oof=cross_val_predict(learner,data.x,data.y,cv=splitter,
                             method="predict_proba" if data.task=="classification" else "predict")
        errors=(np.abs(oof-data.y) if data.task=="regression"
                else 1-oof[np.arange(len(data.y)),data.y.astype(int)])
    else:
        errors=np.zeros(len(data.y))
    median=float(np.median(errors))
    mad=max(float(np.median(np.abs(errors-median))),1e-8)
    suspicious=np.flatnonzero(errors>median+3*mad)
    # A rank-based candidate list is a review request, never proof of wrong labels.
    review_order=np.argsort(-errors,kind="stable")[:max(1,int(.15*len(errors)))]
    discrepancy=float(np.mean(errors>median+3*mad))
    pvalues=[float(ks_2samp(data.x[:,i],data.validation_x[:,i]).pvalue) for i in range(data.x.shape[1])]
    corrected=min(1.,min(pvalues)*len(pvalues))
    gap=max(0.,1-train_loss/max(val_loss,1e-8))
    imbalance=float(counts.min()/max(counts.max(),1)) if data.task=="classification" else 1.
    progress=(learning_curve[0]-learning_curve[-1])/max(abs(learning_curve[0]),1e-8) if learning_curve else None
    unavailable=observed.metadata.get("unavailable_at_inference",[])
    inconsistent=not observed.metadata.get("preprocessing_audit",{}).get("consistent",True)
    confidence={"label_noise":min(.7,.3+discrepancy*2),"class_imbalance":.9 if imbalance<.15 else .15,
                "overfitting":min(.8,gap),"underfitting":.65 if train_loss>constant_loss*.7 else .2,
                "distribution_shift":.8 if corrected<.01 else .15,"missing_features":.25,
                "poor_calibration":min(.75,float(metrics.get("calibration_ece",0))*3),
                "optimization":.7 if progress is not None and progress<.01 and train_loss>constant_loss*.6 else .25,
                "data_leakage":.95 if unavailable or inconsistent else .15}
    evidence={"label_noise":[f"{len(suspicious)} training rows have large out-of-fold disagreement; these are review candidates, not verified errors."],
              "class_imbalance":[f"Training class counts {counts.tolist()}, minority/majority ratio {imbalance:.4f}."],
              "overfitting":[f"Train loss {train_loss:.6g}; validation loss {val_loss:.6g}; normalized gap {gap:.3f}."],
              "underfitting":[f"Training loss {train_loss:.6g} compared with constant predictor {constant_loss:.6g}."],
              "distribution_shift":[f"Bonferroni-corrected minimum marginal KS p={corrected:.6g}; marginal association only."],
              "missing_features":["No observed feature set can prove what an unavailable measurement would add."],
              "poor_calibration":[f"Validation expected calibration error {metrics.get('calibration_ece','not applicable')}."],
              "optimization":[f"Relative initial learning-curve progress {progress}; poor progress has alternative causes."],
              "data_leakage":[f"Unavailable-at-inference feature indices {unavailable}; inconsistent preprocessing audit {inconsistent}."]}
    alternatives={"label_noise":["Rare valid examples","Misspecified OOF model","Missing information"],
                  "class_imbalance":["Class imbalance may not harm the selected metric","Prior shift"],
                  "overfitting":["Validation distribution shift","Small-sample variation","Noisy validation labels"],
                  "underfitting":["Optimization failure","Missing features","Irreducible noise"],
                  "distribution_shift":["Finite-sample imbalance","Multiple-testing variation","Concept and label shift are not identified by marginal feature tests"],
                  "missing_features":["Label noise","Insufficient capacity","Optimization failure"],
                  "poor_calibration":["Small calibration sample","Class-prior difference"],
                  "optimization":["Insufficient capacity","Weak predictive features","A near-optimal model"],
                  "data_leakage":["Legitimate strong predictor when no provenance violation is known","Distribution shift rather than leakage"]}
    findings=[]
    for name in HYPOTHESES:
        applicable=not(name in ("poor_calibration","class_imbalance") and data.task!="classification")
        status="critical_audit" if name=="data_leakage" and (unavailable or inconsistent) else (
            "not_identifiable" if name=="missing_features" else "suspected" if applicable and confidence[name]>=.5 else "unsupported")
        findings.append({"id":name,"hypothesis":name.replace('_',' '),"evidence":evidence[name],
                         "confidence":confidence[name] if applicable else 0.,"evidence_score":confidence[name] if applicable else 0.,
                         "status":status,"causal_status":"unproven","supporting_experiments":[],"refuting_experiments":[],
                         "alternatives":alternatives[name],"proposed_repairs":REPAIRS[name] if applicable else [],
                         "confidence_semantics":"Heuristic evidence score, not a calibrated posterior probability."})
    return {"hypotheses":findings,"observations":{"train_loss":train_loss,"validation_loss":val_loss,
             "validation_metrics":metrics,"learning_curve":learning_curve or [],"class_counts":counts.tolist(),
             "shift_subtypes":{"covariate":"marginal evidence" if corrected<.01 else "not detected",
               "label":"class priors can be described; mechanism not identifiable","concept":"not identifiable from these marginal tests"},
             "oof_disagreement":errors.tolist()},"suspect_rows":review_order.tolist(),
             "costs":{"wall_seconds":monotonic()-started,"cpu_seconds":process_time()-cpu,"gpu_seconds":0.,"diagnostic_fits":3 if splitter else 0}}
