"""Selection on one audit panel. Fit the gate on different molecules only."""
from copy import deepcopy
from itertools import product
import re

import torch
from torch.nn import functional as F

from m6_metrics import canonical, quick
import m7_fusion as fusion
from m6_fold_bank import digest_json
from t2s.models.unified_backbone import AdaptiveRankingGate


def partition(rows, forbidden, n=1024, panel=512):
    val = {r["inchikey"] for r in rows[:panel]}
    if not val or val & forbidden:
        raise ValueError("Selection/test overlap")
    idx = [i for i,r in enumerate(rows) if i >= panel and r["inchikey"] not in val
           and r["inchikey"] not in forbidden][:n]
    cal = {rows[i]["inchikey"] for i in idx}
    if len(idx) != n or not all(cal) or cal & (val | forbidden):
        raise ValueError("Not enough disjoint calibration molecules")
    return idx, dict(indices=idx, panel=panel, count=len(idx), distinct=len(cal),
                     key_digest=digest_json(sorted(cal)), val_intersection=len(cal & val),
                     test_intersection=len(cal & forbidden), selection_test_intersection=len(val & forbidden))


def quality(row):
    return row["exact_count"], row["morgan_fts"]


def grid_select(bank, refs):
    rules, surface = {}, {}
    for name, arm in (("align", fusion.CONTROL), ("smiles", fusion.SMILES), ("grid", fusion.SYMBOLS)):
        points = []
        for lm in (.125, .25, .5, 1.):
            for rule in fusion._rules("single"):
                if rule["arm"] == arm:
                    rule.update(lm=lm)
                    predictions = fusion.choose(bank, rule, bank["signals"].get(arm))
                    points.append(dict(rule=rule, **quick(predictions, refs)))
        surface[name] = points
        rules[name] = max(points, key=quality)["rule"]
    return rules, surface


def features(bank):
    return torch.stack([bank["logp"], bank["cos"], bank["mbr"], bank["signals"][fusion.SYMBOLS]], -1).float()


def weights(model, bank):
    return model(bank["prompt"], bank["abstain"])


@torch.no_grad()
def gated(model, bank):
    return fusion._pick(bank, (weights(model, bank)[:, None]*features(bank)).sum(-1))


def gate_select(cal, cal_refs, val, val_refs, cfg):
    # Include every usable gold slot in the numerator (including beam duplicates).
    positive = torch.tensor([[canonical(x)==canonical(y) for x in row]
                             for row,y in zip(cal["groups"], cal_refs, strict=True)]) & cal["scorable"]
    keep = positive.any(1)
    if not keep.any():
        raise ValueError("No scorable calibration hit")
    u, abstain = cal["prompt"][keep], cal["abstain"][keep]
    pos, ok, x = positive[keep], cal["scorable"][keep], features(cal)[keep]
    torch.manual_seed(42)
    initial = AdaptiveRankingGate(u.size(1), cfg["width"], cfg["prior"])
    models, surface = [], []
    for temp, penalty in product(cfg["temperatures"], cfg["penalties"]):
        model = deepcopy(initial)
        opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=.01)
        for _ in range(cfg["steps"]):
            opt.zero_grad(set_to_none=True)
            w = model(u, abstain)
            v = (x*w[:, None]).sum(-1)/temp
            loss = (v.masked_fill(~ok, -torch.inf).logsumexp(1) -
                    v.masked_fill(~pos, -torch.inf).logsumexp(1)).mean()
            # Keep the prior regularizer independent of abstention frequency.
            prior = model.prior.expand_as(w).clone()
            prior[abstain, 3] = 0.
            objective = loss + penalty*((w-prior)/model.prior).square().mean()
            if not torch.isfinite(objective):
                raise FloatingPointError("Bad gate loss")
            objective.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.step()
        models.append(model.eval())
        surface.append(dict(temperature=temp, l2=penalty, calibration_loss=loss.item(),
                            **quick(gated(model, val), val_refs)))
    i = max(range(len(surface)), key=lambda j: quality(surface[j]))
    return models[i], dict(selected=surface[i], candidates=surface, train_lists=int(keep.sum()),
                           total=len(cal_refs))


def predict(bank, rules, gate):
    pred = {k:fusion.choose(bank, rule, bank["signals"].get(rule["arm"])) for k,rule in rules.items()}
    pred.update(gate=gated(gate, bank), raw16=[r[0] for r in bank["groups"]])
    return pred


@torch.no_grad()
def interpret(gate, bank, descriptions):
    structured = torch.tensor([bool(re.search(r"[0-9]|[\[\]()=]|\b(?:cis|trans|stereo|alpha|beta)\b",
                                              t, flags=re.I)) for t in descriptions])
    w = weights(gate, bank)
    return {name: dict(count=int(m.sum()), abstained=int(bank["abstain"][m].sum()),
                       mean=w[m].mean(0).tolist() if m.any() else None)
            for name,m in (("structured", structured), ("functional_proxy", ~structured))}
