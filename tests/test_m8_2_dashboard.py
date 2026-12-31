"""Synthetic M8-2 telemetry, validation gates and read-only HTML, no SSH or port."""

import hashlib
import json
import shutil
import subprocess

import pytest

from scripts import dashboard_server as dash


def remote(name, reports, lines=()):
    markers = "".join(f"__{k}__\n{v if isinstance(v, str) else json.dumps(v)}\n" for k, v in reports.items())
    output = f"""__GPU__
A800, 92, 21000, 81920, 50, 250
__TMUX__
{name}: 1 windows
__LOGS__
__ACTIVE__
/logs/{name}.log
__ROWS__
{chr(10).join(map(json.dumps, lines))}
__TAIL__
__CHECKPOINTS__
{markers}"""
    return dash.parse_remote(output)


def test_sft_and_rpo_do_not_mix_curves_or_retention():
    sft = [dict(phase="broad", epoch=1, batch=10, samples=500, steps=10, loss_ce=.95),
           dict(phase="deep", epoch=1, batch=5, samples=256, steps=5, loss_ce=.6,
                p_aug=.65, val_exact_256=.23, val_morgan_256=.56, retention=dict(val_nll_256=.46))]
    live = dict(phase="deep", epoch=2, batch=3, steps=5, loss_ce=.5, loss_anchor=.19, bridge_cos=.51)
    report = dict(phase="deep", history=sft, live=live, planned_epochs=40)
    snapshot = remote("m82_sft", {dash.M82_SFT: report})
    for data in (snapshot, dash.merge_snapshot(None, snapshot)):
        run = data["run"]
        assert run["m82"] and run["m82key"] == dash.M82_SFT
        assert len(run["history"]) == 2 and run["latest"]["phase"] == "deep"
        assert run["summary"]["loss_ce"] == .5 and run["summary"]["bridge_cos"] == .51
        assert run["summary"]["exact_match"] == .23 and run["summary"]["morgan_fts"] == .56
        assert run["summary"]["retention_nll"] == .46
        assert run["progress"]["total_batches"] == 5 and run["planned_epochs"] == 40
    # Without the atomic report, an epoch summary can still include batch/steps.
    rows = [dict(row, run=dash.M82_SFT) for row in sft]
    assert len(remote("m82_sft", {}, rows)["run"]["history"]) == 2

    baseline = dict(step=0, val_exact_256=.23, retention=dict(val_exact_256=.3, val_nll_256=.46))
    half = dict(step=41, epoch=.5, loss_pref=.5, delta_r=.36, val_exact_256=.28,
                retention=dict(val_exact_256=.2, val_nll_256=.64))
    rpo = dict(history=[baseline, dict(half, loss_pref=3.), half], best_step=0)
    snapshot = remote("m82_suite", {dash.M82_SFT: dict(report, training_complete=True), dash.M82_RPO: rpo})
    for data in (snapshot, dash.merge_snapshot(None, snapshot)):
        run = data["run"]
        assert run["rpo"] and run["best_step"] == 0
        assert [r["step"] for r in run["history"]] == [0, 41]
        assert run["summary"]["loss_pref"] == .5 and run["summary"]["delta_r"] == .36
        assert run["summary"]["exact_match"] == .28 and run["summary"]["retention_exact"] == .2
        assert run["summary"]["retention_limit"] == pytest.approx(.61)
        assert data["m82"][dash.M82_SFT]["progress"] is None


def test_decode_telemetry_keeps_only_aggregate_progress():
    setup = dict(identity=dict(split="val", key="sft_aug16"), count=512)
    state = remote("m82_suite", {
        "M82_CURSOR": dict(setup=setup, parts=[dict(end=256, sha256="chunk")]),
        "M82_DIAG": dict(generation=dict(sft_raw16=dict(count=512, exact_count=123)))})
    stage = state["m82"][dash.M82]
    assert stage["summary"] == dict(decoded=256, count=512, split="val", decoder="sft_aug16")
    assert stage["val_512"]["sft_raw16"]["exact_count"] == 123
    assert "predictions" not in dash.M82_SCAN and "weights.lock.sha256" in dash.M82_SCAN


def test_suite_fold_mining_replaces_previous_validation_cursor():
    fold = "stage8_2_oof_A"
    last = dict(run=fold, phase="deep", epoch=18, loss_ce=.52)
    rows = [dict(split="val", decoder="sft_dropped_raw16"), last, dict(run=fold, complete=True, leaders={}),
            dict(beam=16, decoded=256, count=13000, batch=80)]
    snapshot = remote("m82_suite", {fold: dict(history=[last], training_complete=True)}, rows)
    for data in (snapshot, dash.merge_snapshot(None, snapshot)):
        run = data["run"]
        assert run["m82key"] == fold and run["summary"]["decoded"] == 256
        assert run["summary"]["count"] == 13000 and "decoder" not in run["summary"]


def test_live_validation_requires_matching_seal_and_training_reports():
    def digest(obj):
        return hashlib.sha256((json.dumps(obj) + "\n").encode()).hexdigest()

    sft, rpo = (dict(training_complete=True, best_step=i) for i in (1, 2))
    generation = dict(sft_greedy=dict(count=512, exact_count=110), rpo_rdkit=dict(count=512, exact_count=140))
    val = dict(generation=generation, ids=["validation-id"])
    lock = dict(source=dict(reports=dict(sft=digest(sft), rpo=digest(rpo))), validation_sha256=digest(val))
    setup = dict(identity=dict(split="chebi", key="sft_greedy", lock=digest(lock)), count=3300)
    reports = {dash.M82_SFT: sft, dash.M82_RPO: rpo, "M82_VAL": val, "M82_LOCK": lock,
               "M82_CURSOR": dict(setup=setup, parts=[dict(end=256)]),
               "M82_SEAL": digest(lock), "M82_DIAG": dict(generation={"sft_greedy": generation["sft_greedy"]})}
    stage = remote("m82_suite", reports)["m82"][dash.M82]
    assert stage["weights_sha256"] == digest(lock) and stage["val_512"]["rpo_rdkit"]["exact_count"] == 140
    assert stage["summary"]["split"] == "chebi" and stage["summary"]["count"] == 3300
    assert not stage["complete"] and "validation-id" not in json.dumps(stage)
    for key in ("M82_VAL", "M82_SEAL", "M82_LOCK", dash.M82_RPO):
        stage = remote("m82_suite", {**reports, key: {}})["m82"][dash.M82]
        assert not stage["summary"]
        assert not stage["weights_sha256"] and set(stage["val_512"]) == {"sft_greedy"}


def test_local_sealed_tracks(tmp_path):
    runs = tmp_path / "m8_2/runs"
    folder = runs / dash.M82

    def write(path, obj):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(json.dumps(obj).encode())
        return hashlib.sha256(path.read_bytes()).hexdigest()

    def row(n):
        return dict(count=n, exact_count=12, exact_match=12/n)

    hashes = {mode: write(runs / name / "metrics.json", dict(training_complete=True, history=[],
                                                            best_step=0 if mode == "rpo" else None))
              for mode, name in (("sft", dash.M82_SFT), ("rpo", dash.M82_RPO))}
    keys = [m+"_"+d for m in hashes for d in ("greedy", "raw10", "raw16", "aug16", "marginal", "space", "rdkit")]
    extra = ["sft_dropped_greedy", "sft_dropped_raw16", "sft_marginal_scaled", "rpo_marginal_scaled"]
    val = dict(generation={k: row(512) for k in keys+extra})
    tracks = dict(production=dict(model="sft", decoder="marginal"), dual_space=dict(model="rpo", decoder="space"),
                  rdkit_ceiling=dict(model="sft", decoder="rdkit"))
    seal = write(folder / "weights.json", dict(tracks, source=dict(reports=hashes),
                                                validation_sha256=write(folder / "validation.json", val)))
    (folder / "weights.lock.sha256").write_text(seal, encoding="ascii")
    head = dict(tracks, weights_sha256=seal, complete=True)
    external = dict(head, retuned=False, paired_disjoint=dict(generation={k: row(583) for k in keys}),
                    all_disjoint=dict(generation={k: row(570) for k in keys}))
    report = dict(head, test_len256={k: row(3273) for k in keys}, test_rdkit={k: row(3300) for k in keys},
                  probe_hits={k: 6 for k in keys}, pcdes_sha256=write(folder / "pcdes_zeroshot.json", external))
    write(folder / "metrics.json", report)
    data = dash.load_artifacts(tmp_path)
    assert not data["errors"]
    stage = data["runs"][dash.M82]
    assert set(stage["val_512"]) == set(keys+extra)
    assert stage["locked"]["production"]["key"] == "sft_marginal"
    assert stage["locked"]["rdkit_ceiling"]["probe_hits"] == 6
    assert stage["locked"]["dual_space"]["all_disjoint"]["count"] == 570
    if shutil.which("node"):
        js = dash.INDEX.read_text(encoding="utf8").split("<script>")[1].split("function m8Comparison()")[0]
        js += "runs=" + json.dumps(data["runs"]) + ";\n"
        js += """
const dom={},document={getElementById:id=>dom[id]??={}};
state={colab:{}}; prepareM82(); m82Comparison();
for (const v of ['规范 B16','随机 B16','多拼写边缘化','长度缩放边缘化','双空间重排','RDKit 上限','去桥贪心',
                 '去桥 B16','3,273','3,300','探针 8','583','570','RPO · 双空间重排']) {
  if (!dom.m82Metrics.innerHTML.includes(v)) throw Error(v);
}
if (!dom.m82Note.textContent.includes(runs.stage8_m8_2.weights_sha256.slice(0,12))) throw Error('lock');
if (!dom.m82Metrics.innerHTML.includes('沿用 SFT 权重')) throw Error('missing step-zero notice');
runs.stage8_2_rpo.best_step=481; m82Comparison();
if (dom.m82Metrics.innerHTML.includes('沿用 SFT 权重')) throw Error('stale step-zero notice');
"""
        subprocess.run(["node"], input=js.encode(), check=True, capture_output=True)
    for path in (folder / "weights.json", folder / "validation.json", runs / dash.M82_RPO / "metrics.json"):
        raw = path.read_bytes()
        path.write_bytes(raw + b" ")
        damaged = dash.load_artifacts(tmp_path)
        assert damaged["errors"] and dash.M82 not in damaged["runs"]
        path.write_bytes(raw)


def test_frontend_renders_old_daemon_log_on_reload():
    html = dash.INDEX.read_text(encoding="utf8")
    for label in (*dash.M82_TRAIN, dash.M82, "CE Loss", "分子空间锚定损失", "Bridge Cosine", "RPO 偏好损失 / 边距"):
        assert label in html
    if not shutil.which("node"):
        return
    js = html.split("<script>")[1].split("function m8Comparison()")[0]
    # Simulate only the DOM properties used by the cards, without binding any HTTP port.
    js += """
const dom={},document={getElementById:id=>dom[id]??={}};
state={colab:{online:true}}; runs={};
live={name:'m82_sft', running:true, history:[], latest:{}, summary:{},
      progress:{run:'stage8_2_dualspace_aug',phase:'deep',epoch:2,loss_ce:.375,bridge_cos:.5}};
remote={tail:[JSON.stringify({run:'stage8_2_dualspace_aug',phase:'deep',epoch:1,batch:3,samples:24,
       val_exact_256:.25,val_morgan_256:.55,retention:{val_nll_256:.4}})]};
prepareM82();m82Comparison();
for(const v of ['0.3750','0.5000','25.00%','0.5500','0.4000']){
  if(!dom.m82Pipeline.innerHTML.includes(v))throw Error(v);
}
"""
    subprocess.run(["node"], input=js.encode(), check=True, capture_output=True)
