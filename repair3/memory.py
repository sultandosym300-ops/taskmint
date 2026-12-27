"""Source-separated, deduplicated validation experience and cost-aware action ranking."""
import math
import numpy as np


def rank_actions(actions,context,memory,history):
    matches=[]
    seen=set()
    for row in memory:
        if row.get("source_id")==context["source_id"]:
            continue
        if any(row.get(k)!=context.get(k) for k in ("task","metric","classes")):
            continue
        # Cross-model transfer is allowed only within these two explicitly compatible numeric adapters.
        if row.get("family") not in ("linear","mlp") or context["family"] not in ("linear","mlp"):
            continue
        identity=(row.get("source_id"),row.get("action"),row.get("family"))
        if identity in seen:
            continue
        seen.add(identity)
        distance=abs(math.log(max(row.get("features",1),1)/max(context["features"],1)))
        distance+=abs(math.log(max(row.get("rows",1),1)/max(context["rows"],1)))
        distance+=sum(abs(row.get("signals",{}).get(k,0)-v) for k,v in context["signals"].items())/9
        if row.get("family")!=context["family"]:
            distance+=.75
        similarity=1/(1+distance)
        reward=float(np.clip(row.get("validation_gain_fraction",0),-1,1))
        cost=max(float(row.get("cpu_seconds",.01)),.001)
        matches.append({"case_id":str(row.get("case_id","historical")),"source_id":row.get("source_id"),
                        "action":row.get("action"),"similarity":similarity,"reward":reward,"cost":cost,
                        "rank_contribution":3*similarity*reward/(1+cost),
                        "model_transfer":row.get("family")!=context["family"]})
    ranked=[]
    for action in actions:
        related=[m for m in matches if m["action"]==action["id"]]
        bonus=float(np.mean([m["rank_contribution"] for m in related])) if related else 0.
        outcomes=[h for h in history if h["action"]==action["id"]]
        update=float(np.mean([h["validation_gain_fraction"]/(1+h["cpu_seconds"]) for h in outcomes])) if outcomes else 0.
        score=action["base"] + bonus + update - .08*action["cost"] - action["risk"]*.2
        ranked.append({**action,"score":score,"memory_influences":related,"history_update":update})
    return sorted(ranked,key=lambda a:(-a["score"],a["id"]))
