"""M9 telemetry fixtures: no SSH, remote data, dashboard process or port."""

import hashlib
import json
import shutil
import subprocess

from scripts import dashboard_server as dash


def _snapshot(rows, reports):
    log = "\n".join(map(json.dumps, rows))
    markers = "".join(f"__{name}__\n{json.dumps(data)}\n" for name, data in reports.items())
    return dash.parse_remote(f"""__GPU__
A800, 93, 42000, 81920, 50, 240
__TMUX__
m9_1: 1 windows
__LOGS__
__ACTIVE__
/logs/m9_1.log
__ROWS__
{log}
__TAIL__
{log}
__CHECKPOINTS__
__M9_FREE__
{27 * 2**30}
{markers}""")


def _align(n, r):
    return {"count": n, "t2m_r@1": r, "m2t_r@1": .42, "m2t_r@5": .61, "t2m_r@10": .85}


def test_m9_native_validation_separate_from_legacy_and_retention():
    vae = dict(run=dash.M9_VAE, phase="vae", epoch=2, loss=.55,
               val_len256=dict(count=3274, exact_match=.98),
               val_len384=dict(count=3290, exact_match=.95, morgan_fts=.97, validity=1.))
    broad = dict(run=dash.M9_ALIGN, phase="broad", epoch=1, phase_epoch=1,
                 loss=1., val_len256=_align(3274, .67), val_len384=_align(3290, .65),
                 retention_m9=_align(512, .21))
    live = dict(run=dash.M9_ALIGN, phase="hard", epoch=7, phase_epoch=1, batch=12,
                batches=51, global_step=9000, loss=.75)
    reports = {
        dash.M9_VAE: dict(training_complete=True, history=[vae], progress=live, active_dims=2048,
                          latent=dict(active_dims=1732), test=dict(exact_match=1.)),
        dash.M9_ALIGN: dict(history=[dict(broad, loss=2.), broad], progress=live),
    }
    snapshot = _snapshot([vae, broad, live], reports)
    for data in (snapshot, dash.merge_snapshot(None, snapshot)):
        assert data["free_bytes"] == 27 * 2**30
        result = data["m9"][dash.M9_VAE]
        assert result["complete"] and result["progress"] is None
        assert result["summary"]["active_dims"] == 2048
        assert result["summary"]["exact_match"] == .95 and result["summary"]["morgan_fts"] == .97
        assert result["panels"]["val_len256"]["exact_match"] == .98
        run = data["run"]
        assert run["running"] and run["m9key"] == dash.M9_ALIGN
        assert len(run["history"]) == 1 and run["latest"]["loss"] == 1.
        assert "exact_match" not in run["summary"]
        assert run["summary"]["t2m_r@1"] == .65 and run["summary"]["m2t_r@5"] == .61
        assert run["panels"]["retention_m9"]["t2m_r@1"] == .21
        assert run["summary"]["loss"] == .75 and run["progress"]["total_batches"] == 51
    # A combined log without atomic reports must still isolate the two runs.
    log = _snapshot([vae, broad, live], {})["run"]
    assert len(log["history"]) == 1 and log["summary"]["t2m_r@1"] == .65
    assert "exact_match" not in log["summary"]
    progress = dash.parse_log([json.dumps(live), "phase=hard epoch=1 batch=12/51 loss=.75"])["progress"]
    assert progress["epoch"] == 7 and progress["global_step"] == 9000
    assert "deny_keys" not in dash.M9_SCAN and "eval_m9_1" not in dash.M9_SCAN


def test_m9_archive_requires_all_overlap_checks(tmp_path):
    path = tmp_path / "m9_1"
    path.mkdir()
    clean = {"inchikeys": 0, "connectivity": 0, "cids": 0}
    meta = dict(paired_count=700001, natural_count=400001, iupac_count=300000,
                unlabeled_count=1020000, complete=True)
    (path / "vae_metrics.json").write_text(json.dumps(dict(
        training_complete=True, val_len384=dict(exact_match=.96), winner=dict(epoch=8),
        val_len256=dict(exact_match=.97), test=dict(exact_match=1.))))
    for audit, ok in ((clean, True), (dict(clean, connectivity=1), False), ({}, False)):
        meta["overlap"] = dict(paired=clean, unlabeled=audit)
        (path / "manifest.json").write_text(json.dumps(meta))
        runs = dash.load_artifacts(tmp_path)["runs"]
        assert runs[dash.M9_CORPUS]["complete"] is ok
        assert runs[dash.M9_VAE]["summary"]["exact_match"] == .96
        assert runs[dash.M9_VAE]["best_epoch"] == 8


def test_m9_html_fallback_without_restarting_the_server():
    html = dash.INDEX.read_text(encoding="utf8")
    for label in (dash.M9_VAE, dash.M9_ALIGN, "重建质量 · 验证 ≤ 384", "双向检索 · 验证 ≤ 384"):
        assert label in html
    if not shutil.which("node"):
        return
    js = html.split("<script>")[1].split("function prepareM82()")[0] + """
const dom={},document={getElementById:id=>dom[id]??={}};
state={colab:{online:true}};runs={};remote={tail:[]};
const vae={run:"stage9_vae_xl",phase:"vae",epoch:2,val_len384:{count:3290,exact_match:.94}};
const align={run:"stage9_align_v5",phase:"broad",epoch:1,val_len256:{count:3274,"t2m_r@1":.8},
             val_len384:{count:3290,"t2m_r@1":.68,"m2t_r@1":.63}};
live={name:"m9_1",running:true,history:[vae,align],summary:{},
      progress:{run:align.run,phase:"broad",epoch:2,batch:20,total_batches:100,loss:.75}};
prepareM9();m9Comparison();
if(live.history.length!==1||live.summary["t2m_r@1"]!==.68) throw Error("mixed curves");
for(const v of ["20 / 100","0.7500","68.00%","63.00%"]){
  if(!dom.m9Pipeline.innerHTML.includes(v))throw Error(v);
}
if(!dom.m9Metrics.innerHTML.includes("80.00%")||dom.m9Metrics.innerHTML.includes("94.00%"))
  throw Error("mixed panels");
"""
    subprocess.run(["node"], input=js.encode(), check=True)


def test_m9_final_scores_require_verified_archive_and_do_not_replace_validation(tmp_path):
    path = tmp_path / "m9_1"
    path.mkdir()
    sums = {name: hashlib.sha256(name.encode()).hexdigest() for name in
            ("vae_xl_best.pt", "align_v5_best.pt", "latent_stats.pt", "vocab_selfies_m9.json")}

    def publish(name, data):
        raw = json.dumps(data).encode()
        (path / name).write_bytes(raw)
        sums[name] = hashlib.sha256(raw).hexdigest()

    counts = dict(val_len256=3274, val_len384=3289, test_len256=3273, test_len384=3290,
                  pcdes_583=583, pcdes_570=570)
    clean = dict(inchikeys=0, connectivity=0, cids=0)
    publish("manifest.json", dict(complete=True, paired_count=64, unlabeled_count=60,
                                  split_counts=counts, overlap=dict(paired=clean, unlabeled=clean),
                                  sha256={"vocab_selfies_m9.json": sums["vocab_selfies_m9.json"]}))
    publish("vae_metrics.json", dict(training_complete=True, val_len384=dict(exact_match=.96)))
    publish("align_metrics.json", dict(complete=True, val_len384=_align(3289, .72),
                                       retention_m9=_align(512, .31)))
    final = dict(complete=True, smoke=False, retuned=False, manifest_sha256=sums["manifest.json"],
                 vae_sha256=sums["vae_xl_best.pt"], align_sha256=sums["align_v5_best.pt"],
                 stats_sha256=sums["latent_stats.pt"], vae_metrics_sha256=sums["vae_metrics.json"],
                 align_metrics_sha256=sums["align_metrics.json"],
                 retrieval={k: _align(n, .44 if k.startswith("pcdes") else .72) for k, n in counts.items()},
                 reconstruction={k: dict(count=n, exact_match=.96) for k, n in counts.items() if k != "pcdes_583"},
                 comparison_m7_2_v4={"pcdes_570": dict(delta_pp=dict(t2m=6.63, m2t=-1.25))},
                 text_cache=dict(dims=dict(e_text=512, pooled=1024), online_bit_exact_rows=3289,
                                 counts=dict(train_no_leak=4, external=60, val=3289, retention=512)))
    publish("eval_m9_1.json", final)
    assert dash.load_artifacts(tmp_path)["m9_eval"] is None

    def seal():
        (path / "SHA256SUMS").write_bytes("".join(f"{h}  {name}\n" for name, h in sums.items()).encode())

    seal()
    local = dash.load_artifacts(tmp_path)
    assert not local["errors"] and local["m9_eval"]["retrieval"]["pcdes_570"]["count"] == 570
    assert local["runs"][dash.M9_ALIGN]["summary"]["t2m_r@1"] == .72
    if shutil.which("node"):
        js = dash.INDEX.read_text(encoding="utf8").split("<script>")[1].split("function prepareM82()")[0]
        js += "\nstate={local:" + json.dumps(local) + """};
const dom={},document={getElementById:id=>dom[id]??={}};
runs={...state.local.runs};remote={m9:{stage9_align_v5:{complete:false}}};
prepareM9();m9Comparison();
for(const v of ["测试 ≤ 384","3,290","PCDes 583","PCDes 570（严格）","44.00%","+6.63","-1.25",
                "保留集","31.00%","验证集逐位一致 3,289 条"]){
  if(!dom.m9Metrics.innerHTML.includes(v))throw Error(v);
}
if(!dom.m9Pipeline.innerHTML.includes("72.00%"))throw Error("lost validation headline");
"""
        subprocess.run(["node"], input=js.encode(), check=True)
    publish("eval_m9_1.json", dict(final, active_dims=2048))
    assert dash.load_artifacts(tmp_path)["m9_eval"] is None  # stale SHA256SUMS
    final["retrieval"]["pcdes_570"]["count"] = 583
    publish("eval_m9_1.json", final)
    seal()
    assert dash.load_artifacts(tmp_path)["m9_eval"] is None  # wrong panel even with fresh hashes
