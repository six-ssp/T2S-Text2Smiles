"""Local dashboard acceptance tests. No sockets, remote reads, or training imports."""

from datetime import datetime, timedelta, timezone
import hashlib
import json
import shutil
import subprocess

import pytest

from scripts import dashboard_server as dash


NOW = datetime(2027, 1, 1, 15, 35, tzinfo=timezone.utc)
SFT, FOLD_A, FOLD_B = dash.M92_TRAIN
BROAD = dict(run=SFT, phase="broad", epoch=1, batch=3700, steps=8399, global_step=3700,
             seconds=883.17, loss=1.09, loss_ce=.95, loss_anchor=.58, bridge_cos=.79)


def snapshot(*rows, job="m92_sft", reports=None):
    log = "\n".join(json.dumps(r) for r in rows)
    sections = "".join(f"__{k}__\n{json.dumps(v)}\n" for k, v in (reports or {}).items())
    data = dash.parse_remote(f"""__GPU__
NVIDIA A800 80GB PCIe, 97, 72407, 81920, 60, 294.47
__TMUX__
m92_suite: 1 windows
__LOGS__
__ACTIVE__
/root/autodl-tmp/t2s_work/logs/{job}.log
__ROWS__
{log}
__TAIL__
{log}
__CHECKPOINTS__
__M9_FREE__
{24 * 2**30}
{sections}""")
    return dict(online=True, enabled=True, host="a800", last_ok_at=NOW.isoformat(),
                last_ok_data=dash.merge_snapshot(None, data))


def test_live_snapshot_before_m92_reports_and_beijing_rollover():
    c = snapshot(dict(run=SFT, phase="prepare", step="tokenize", replay=4616),
                 dict(run=SFT, phase="broad", planned_epochs=4, steps_per_epoch=8399), BROAD)
    data = c["last_ok_data"]
    data.pop("m92")
    data["tmux"].append("m92_sft")
    p = dash.build_progress(c, at=NOW)
    assert p["active_run"] == SFT and p["phase"] == "broad" and p["running"]
    assert (p["loss_ce"], p["loss_anchor"], p["bridge_cos"]) == (.95, .58, .79)
    rate = 883.17/3700
    assert p["batch_pct"] == pytest.approx(370000/8399)
    assert p["phase_pct"] == pytest.approx(p["batch_pct"]/4)
    assert p["sec_per_batch"] == pytest.approx(rate)
    assert p["sec_per_epoch"] == pytest.approx(8399*rate)
    assert p["epoch_eta_sec"] == pytest.approx((8399-3700)*rate)
    assert p["phase_eta_sec"] == pytest.approx((4*8399-3700)*rate)
    stages = p["pipeline_stages"]
    assert [s["status"] for s in stages] == ["running"]+["pending"]*4
    assert stages[0]["remaining_sec"] == p["phase_eta_sec"]
    assert 0 < p["pipeline_pct"] < p["phase_pct"]
    assert p["pipeline_eta_sec"] == sum(s["remaining_sec"] for s in stages)
    finish = NOW + timedelta(hours=8, seconds=p["pipeline_eta_sec"])
    assert finish.day == 2 and p["estimated_finish_local"] == finish.strftime("%m-%d %H:%M")
    h = p["remote_health"]
    assert not h["alert"] and h["free_gib"] == 24 and h["gpu"] == data["gpu"]


def test_deep_resume_uses_atomic_live_and_preserves_validation():
    epoch = dict(BROAD, samples=1075000, epoch=4, batch=8399, global_step=33596, val_exact_256=.25,
                 retention={"retention_m7": dict(nll=.51), "retention_m9": dict(nll=.49)})
    live = dict(BROAD, phase="deep", steps=241, epoch=3, batch=100, global_step=34178, seconds=25.)
    c = snapshot(epoch, reports={SFT: dict(live=live, history=[epoch], planned_epochs=42)})
    report = c["last_ok_data"]["m92"][SFT]
    assert report["exact"] == .25 and report["history"][0]["retention_m9_nll"] == .49
    p = dash.build_progress(c, at=NOW)
    assert p["phase"] == "deep" and p["planned_epochs"] == 42
    assert p["phase_pct"] == pytest.approx(100*(2+100/241)/42)
    assert p["phase_eta_sec"] == (40*241-100)*.25
    assert [s["status"] for s in p["pipeline_stages"][:2]] == ["done", "running"]


def test_suite_folds_training_then_unnamed_beam_chunks():
    for i, fold in enumerate((FOLD_A, FOLD_B)):
        row = dict(BROAD, run=fold, phase="deep", epoch=4, batch=50, steps=120, seconds=10)
        c = snapshot(row, job="m92_suite")
        p = dash.build_progress(c, at=NOW)
        assert p["stage"] == "oof" and p["active_run"] == fold and p["planned_epochs"] == 20
        train = p["pipeline_stages"][2]
        assert i*50 < train["progress_pct"] < (i+1)*50
        beam = dict(beam=16, decoded=2048, count=4096, seconds=285, batch=64)
        c = snapshot(row, dict(run=fold, complete=True, leaders={}), beam, job="m92_suite",
                     reports={fold: dict(history=[row], training_complete=True)})
        p = dash.build_progress(c, at=NOW)
        assert p["unit"] == "prompt" and p["batch"] == 2048 and p["epoch_eta_sec"] == 285
        assert train["progress_pct"] < p["phase_pct"] < (i+1)*50
        assert p["phase_eta_sec"] >= 285 and p["pipeline_stages"][2]["status"] == "running"


def test_verifier_arm_and_elapsed_instead_of_epoch_seconds():
    for i, arm in enumerate(dash.M92_ARMS):
        key = dash.M92_VER + "_" + arm
        live = dict(epoch=2, batch=100, steps=1024, global_step=1124, loss=.43)
        report = dict(live=live, elapsed=281, config=dict(epochs=3))
        c = snapshot(dict(run=dash.M92_VER, arm=arm, **live), job="m92_suite", reports={key: report})
        p = dash.build_progress(c, at=NOW)
        assert p["active_run"] == key and p["stage"] == "verifier"
        assert p["sec_per_batch"] == .25 and p["phase_eta_sec"] == (2048-100)*.25
        stage = p["pipeline_stages"][3]
        assert stage["status"] == "running" and i*50 < stage["progress_pct"] < (i+1)*50
        assert stage["remaining_sec"] == p["phase_eta_sec"]+(1-i)*3*256


def test_suite_header_between_folds_does_not_inherit_a_beam_offset():
    c = snapshot(dict(BROAD, run=FOLD_A, phase="deep"),
                 dict(beam=16, count=4096, decoded=4096, seconds=690, batch=64), job="m92_suite")
    c["last_ok_data"]["tail"].append("[2027-01-01T15:34:56Z] m92_oof_B revision=test python ...")
    p = dash.build_progress(c, at=NOW)
    assert p["active_run"] == FOLD_B and p["unit"] == "batch" and p["batch"] is None
    assert p["pipeline_stages"][2]["progress_pct"] == 50


def test_flat_report_and_cache_file_without_remote_access(tmp_path):
    data = dict(tmux=["m92_sft", "m92_suite"], free_bytes=13*2**30,
                active_log="/logs/m92_sft.log", **{SFT: dict(live=BROAD, history=[])})
    (tmp_path/"live_a800.json").write_bytes(json.dumps(data).encode())
    t = dash.Telemetry(tmp_path, remote=False, remote_host="a800")
    t.refresh()
    state = t.snapshot()
    assert state["remote_health"]["free_gib"] == 13
    assert state["progress"]["batch_pct"] == pytest.approx(370000/8399)
    assert state["progress"]["pipeline_eta_sec"] is None
    assert not state["colab"]["online"] and state["remote_health"]["alert"]
    assert state["overview"]["best"]["exact"] == 1146/3273
    json.dumps(state, allow_nan=False)


def final_status():
    # Invented fixture values, deliberately different best tracks across panels.
    scores = {panel: dict(pure=.28, space=.33, neuro=.37, smiles=.35) for panel in dash.M92_COUNTS}
    scores["test_rdkit"].update(neuro=.368, pure=.38)
    scores["pcdes_570"].update(neuro=.06, space=.07)
    return dict(phase="complete", complete=True, weights_sha256="a"*64, scores=scores)


def test_validation_seal_then_heldout_order_no_double_count():
    seen = []
    for phase, count in (("val", 512), ("sealed", None), ("chebi", 3300), ("probes", 8), ("pcdes", 583)):
        status = dict(phase=phase, decoder="raw16" if count else None)
        rows = [dict(run=dash.M92_EVAL, count=count, **status)]
        if count:
            rows.append(dict(beam=16, decoded=count//2, count=count, seconds=70, batch=64))
        c = snapshot(*rows, job="m92_suite", reports={dash.M92_EVAL: status})
        p = dash.build_progress(c, at=NOW)
        assert p["stage"] == "eval" and p["phase"] == phase
        assert p["pipeline_eta_sec"] > 0 and p["pipeline_stages"][-1]["status"] == "running"
        seen.append(p["pipeline_pct"])
    assert all(a < b for a, b in zip(seen, seen[1:]))
    c = snapshot(job="m92_locked", reports={dash.M92_EVAL: final_status()})
    p = dash.build_progress(c, at=NOW)
    assert p["pipeline_pct"] == 100 and p["pipeline_eta_sec"] == 0 and p["complete"]
    assert all(s["status"] == "done" for s in p["pipeline_stages"])


@pytest.mark.parametrize("bad", [dict(batch=0), dict(steps=0), dict(seconds=-2), dict(seconds=float("inf")),
                                 dict(steps=None, seconds=float("nan")), dict(batch=-5), dict(epoch=None)])
def test_missing_and_invalid_samples(bad):
    c = snapshot(dict(BROAD, **bad))
    p = dash.build_progress(c, at=NOW)
    json.dumps(p, allow_nan=False)
    assert p["pipeline_eta_sec"] is p["estimated_finish_local"] is None
    assert all(v is None or v >= 0 for k, v in p.items() if k.endswith(("_sec", "_pct")))


def test_stale_offline_low_disk_and_missing_data(tmp_path):
    t = dash.Telemetry(tmp_path, remote=False, remote_host="a800")
    state = t.snapshot()
    assert not state["remote_health"]["online"] and state["remote_health"]["alert"]
    assert state["progress"]["pipeline_eta_sec"] is None
    json.dumps(state, allow_nan=False)
    c = snapshot(BROAD)
    c["last_ok_data"]["free_bytes"] = 14*2**30
    assert not dash.build_progress(c, at=NOW+timedelta(seconds=180))["remote_health"]["alert"]
    c["last_ok_data"]["free_bytes"] -= 1
    assert dash.build_progress(c, at=NOW)["remote_health"]["alert"]
    c.update(online=False, error="timeout")
    p = dash.build_progress(c, at=NOW+timedelta(seconds=181))
    assert len(p["remote_health"]["alerts"]) == 3 and p["remote_health"]["error"] == "timeout"
    assert p["batch_pct"] > 0 and p["epoch_eta_sec"] is p["estimated_finish_local"] is None
    c.update(online=True, error=None)
    assert not dash.build_progress(c, at=NOW+timedelta(seconds=181))["fresh"]


def test_generic_m9_m82_and_plain_text():
    for key in (dash.M9_ALIGN, dash.M82_TRAIN[0], "other"):
        data = dict(tmux=[key], run=dict(name=key, running=True, planned_epochs=10,
                    progress=dict(epoch=3, batch=10, total_batches=40, seconds=2)))
        p = dash.build_progress(dict(online=True, last_ok_data=data), at=NOW)
        assert not p["pipeline_stages"] and p["phase_pct"] == 22.5 and p["epoch_eta_sec"] == 6
    data = dict(tmux=["m92_sft"], tail=["phase=broad epoch=1/4 batch=3700/8399 seconds=883.17"])
    p = dash.build_progress(dict(online=True, last_ok_data=data), at=NOW)
    assert p["batch"] == 3700 and p["steps"] == 8399 and p["phase_eta_sec"] > 0


def test_gap_basis_and_only_locked_generation_updates():
    o = dash.build_overview({}, {})
    assert [p["delta_pp"] for p in o["baselines"]] == [10.81, 8.81, 3.91, 2.81, .71, -.79, -6.29, -17.19, -17.99]
    assert o["next_baseline"]["name"] == "MolBridge-Gen" and o["best"]["full"] == 1146/3300
    for change in (dict(complete=False), dict(weights_sha256=None), dict(phase="val"),
                   dict(scores=dict(test_len256={"neuro": .99})), dict(smoke=True)):
        assert dash.build_overview({}, dict(m92={dash.M92_EVAL: dict(final_status(), **change)})) == o
    data = snapshot(job="m92_locked", reports={dash.M92_EVAL: final_status()})["last_ok_data"]
    o = dash.build_overview({}, data)
    assert o["best"]["exact"] == .37 and o["best"]["full"] == .368 and o["best"]["pcdes"] == .06
    assert o["next_baseline"]["name"] == "BioT5" and o["next_baseline"]["delta_pp"] == -4.3
    data["m92"][dash.M92_EVAL]["scores"]["test_len256"].update(neuro=.34)
    o = dash.build_overview({}, data)
    assert o["best"]["exact"] == 1146/3273 and o["m92"]["exact"] == .35


def test_local_final_enrichment_requires_consistent_archive(tmp_path):
    root = tmp_path/"m9_2"
    files = {}

    def publish(name, obj):
        path = root/"runs"/name
        path.parent.mkdir(parents=True, exist_ok=True)
        raw = json.dumps(obj).encode()
        path.write_bytes(raw)
        files["runs/"+name] = hashlib.sha256(raw).hexdigest()

    status = final_status()
    publish(dash.M92_EVAL+"/weights.json", {"source": {"smoke": False}})
    status["weights_sha256"] = files["runs/"+dash.M92_EVAL+"/weights.json"]
    for key, path in dash.M92_FILES.items():
        publish(path, status if key == dash.M92_EVAL else dict(training_complete=True))
    result = dict(complete=True, weights_sha256=status["weights_sha256"])
    for panel, count in dash.M92_COUNTS.items():
        result[panel] = dict(count=count, oracle16=dict(exact_match=.48), generation={
            arm: dict(exact_match=v, inchi_exact=.38, morgan_fts=.7, fcd=.28)
            for arm, v in status["scores"][panel].items()})
    publish(dash.M92_EVAL+"/metrics.json", result)
    (root/"SHA256SUMS").write_bytes("".join(f"{h}  {name}\n" for name, h in files.items()).encode())
    local = dash.load_artifacts(tmp_path)
    assert not local["errors"]
    best = dash.build_overview(local, {})["best"]
    assert best["inchi"] == .38 and best["oracle"] == .48 and best["fcd"] == .28
    publish(dash.M92_EVAL+"/metrics.json", dict(result, complete=False))
    assert not dash.load_artifacts(tmp_path)["m92"]


@pytest.mark.skipif(not shutil.which("node"), reason="Node.js not installed")
def test_offline_js_render_hero_gaps_curves_and_refresh(tmp_path):
    html = dash.INDEX.read_text(encoding="utf-8")
    assert html.index('id="progressHero"') < html.index('id="overview"') < html.index('id="m92"')
    assert html.index('<details id="archive">') < html.index('id="m82"') < html.index('id="trainingCharts"')
    report = dict(history=[dict(BROAD, epoch=1, batch=100, global_step=100, val_exact_256=.33,
                                retention={"retention_m7": dict(nll=.56), "retention_m9": dict(nll=.59)})],
                  live=BROAD)
    c = snapshot(BROAD, reports={SFT: report})
    c["last_ok_at"] = datetime.now(timezone.utc).isoformat()
    t = dash.Telemetry(tmp_path, remote=False, remote_host="a800")
    t.publish(colab=c)
    state = t.snapshot()
    next_view = dash.build_overview({}, dict(m92={dash.M92_EVAL: final_status()}))
    js = html.split("<script>")[1].split("setInterval(")[0]
    js = r"""
// DOM surface used by the offline SVG renderer, including chart relocation.
class Element {
  constructor(id) {
    this.id=id; this.style={}; this.children=[]; this.parentElement={}; this.clientWidth=430;
    this.clientHeight=202; this.hidden=false; this.value=''; this.textContent='';
  }
  set innerHTML(value) {
    this.html=value;
    if(value.includes('class="plot"'))this.children=[new Element(),new Element(),new Element()];
    if(value.includes('class="tip"'))this.children=[new Element(),new Element()];
  }
  get innerHTML(){return this.html||''}
  get firstChild(){return this.children[0]}
  get firstElementChild(){return this.firstChild}
  get lastElementChild(){return this.children.at(-1)}
  append(el){el.parentElement=this;this.children.push(el)}
  replaceChildren(...els){this.children=els;this.value=els[0]?.value||''}
  querySelector(){return new Element()}
  closest(){return null}
  after(){}
  insertAdjacentHTML(_,value){this.html+=value}
}
const dom={},document={getElementById:id=>dom[id]??=new Element(id),createElement:()=>new Element()};
const Option=class{constructor(label,value){this.value=value}};
const window={addEventListener(){}};
function check(condition,message){if(!condition)throw Error(message)}
""" + js + "\nrender(" + json.dumps(state, allow_nan=False) + """);
const text=['liveHeadline','liveSteps','liveBars','kpiStrip','gapBars','protocols','generations']
  .map(id=>dom[id].innerHTML).join(' ');
for(const token of ['北京时间','动态预计完工','剩余','3,700 / 8,399','Broad 预训练','Deep 精调',
  'Beam-16','Verifier v3','val_512','流水线总进度','35.01%','34.73%','35.44%','59.55%','0.2909',
  '78.95%','+8.13 pp','45.96%','+8.59 pp','97.46%','已反超 +10.81 pp','距目标 -0.79 pp',
  'MolBridge-Gen','BioT5','LDMol','M3A','M9-2 待终评'])check(text.includes(token),token);
check(!/NaN|Infinity|undefined/.test(text),'non-finite UI');
check(dom.healthAlert.hidden,'healthy');
check(dom.charts.children.length===4,'M9-2 charts');
for(const chart of dom.charts.children)check(chart.lastElementChild.innerHTML.includes('<svg'),'missing series');
state.overview=""" + json.dumps(next_view) + """;
liveOverview();
check(dom.kpiStrip.innerHTML.includes('37.00%')&&dom.kpiStrip.innerHTML.includes('-4.30 pp'),'new best');
render(""" + json.dumps(dash.Telemetry(tmp_path, remote=False).snapshot()) + """);
check(!dom.healthAlert.hidden&&dom.healthAlert.textContent.includes('SSH'),'offline warning');
"""
    subprocess.run(["node"], input=js.encode(), check=True)
