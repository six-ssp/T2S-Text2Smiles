"""Dashboard checks: synthetic logs, local-only artifacts and loopback HTTP."""

from http.client import HTTPConnection
import hashlib
import json
import os
import subprocess
import threading
import time

from scripts import dashboard_server as dash


def test_short_snapshot(tmp_path, monkeypatch):
    output = """__GPU__
Tesla T4, 91, 6123, 15360, 78, 61
__TMUX__
stage2_align: 1 windows
__LOGS__
__ACTIVE__
/content/t2s_work/logs/stage2_align.log
__ROWS__
{"epoch":1,"m2t_r@5":0.4,"t2m_r@10":0.6}
__TAIL__
epoch=2 batch=1/203 loss=1.5
__CHECKPOINTS__
"""
    def command(cmd, **kwargs):
        assert "flock" in cmd and "15" in cmd
        assert "echo; echo __CHECKPOINTS__" in cmd[-1]
        return subprocess.CompletedProcess(cmd, 0, stdout=output)

    monkeypatch.setattr(dash.subprocess, "run", command)
    dash.Telemetry(tmp_path, write_snapshot=True).refresh()
    snap = dash.decode((tmp_path / "live_colab.json").read_bytes())
    assert snap["run"]["progress"]["batch"] == 1
    assert snap["run"]["summary"]["m2t_r@5"] == .4
    assert not (tmp_path / "live_colab.json.tmp").exists()


def test_a800_snapshot_host_isolation_and_verifier_progress(tmp_path, monkeypatch):
    colab = tmp_path / "live_colab.json"
    colab.write_text('{"gpu":{"name":"Tesla T4"}}')
    os.utime(colab, (time.time()+60, time.time()+60))
    log = """__GPU__
NVIDIA A800 80GB PCIe, 97, 9032, 81920, 59, 206
__TMUX__
m62_train: 1 windows
__LOGS__
__ACTIVE__
/root/autodl-tmp/t2s_work/logs/m62_train.log
__ROWS__
{"arm":"smiles_only","epoch":3,"loss":1.5}
{"arm":"neuro_symbolic","epoch":1,"batch":100,"steps":768,"loss":1.3}
__TAIL__
{"arm":"neuro_symbolic","epoch":1,"batch":100,"steps":768,"loss":1.3}
__CHECKPOINTS__
"""
    def command(cmd, **kwargs):
        assert cmd[-2] == "a800" and "flock" not in cmd
        assert "/root/autodl-tmp/t2s_work" in cmd[-1] and "/content" not in cmd[-1]
        return subprocess.CompletedProcess(cmd, 0, stdout=log)

    monkeypatch.setattr(dash.subprocess, "run", command)
    t = dash.Telemetry(tmp_path, write_snapshot=True, remote_host="a800")
    t.refresh()
    status = t.snapshot()["colab"]
    assert status["host"] == "a800" and status["online"]
    assert status["last_ok_data"]["gpu"]["memory_total_mib"] == 81920
    run = status["last_ok_data"]["run"]
    assert run["running"] and run["phase"] == "neuro_symbolic"
    assert run["progress"]["total_batches"] == 768 and len(run["history"]) == 1
    assert run["latest"]["phase"] == "smiles_only" and run["latest"]["epoch"] == 3
    assert (tmp_path / "live_a800.json").is_file() and "Tesla T4" in colab.read_text()


def test_two_phase_progress():
    rows = [
        "Phase A: 8 epochs, 200 samples",
        "epoch=1 batch=100/100 loss=0.31 grad=1.65 elapsed=23.2s",
        '{"phase":"A","epoch":1,"loss":0.31,"planned_epochs":1,"global_step":100}',
        "Phase B: 60 epochs, 26015 samples",
        '{"epoch":1,"recon_loss":0.17,"kl_raw":2,"inv_loss":0.01,"lr":1e-4,'
        '"val_exact_512":0.42,"val_valid_512":1,"val_morgan_512":0.78,'
        '"mu_std":0.4,"active_dims":510}',
        '{"epoch":2,"loss":0.15}',
        "epoch=3 batch=120/1600 loss=0.14 grad=3.5e-2 elapsed=12.1s",
        '{"epoch":3,',
    ]
    run = dash.parse_log("\r\n".join(rows))
    assert [r["phase"] for r in run["history"]] == ["A", "B", "B"]
    assert run["latest"]["epoch"] == 2 and run["planned_epochs"] == 60
    assert run["summary"]["exact_match"] == .42
    assert run["summary"]["eval_phase"] == "B"
    assert run["summary"]["morgan_fts"] == .78
    assert run["summary"]["active_dims"] == 510
    assert run["progress"] == dict(phase="B", epoch=3, batch=120, total_batches=1600,
                                   loss=.14, grad=.035, elapsed=12.1)
    assert dash.parse_log(rows + ['{"epoch":3,"loss":0.13}'])["progress"] is None


def test_alignment_and_flow():
    align = dash.parse_log('{"epoch":2,"t2m_r@1":0.3,"t2m_r@5":0.5,"t2m_r@10":0.6}')
    assert [align["summary"][f"t2m_r@{k}"] for k in (1, 5, 10)] == [.3, .5, .6]
    flow = dash.parse_log('{"global_step":84,"flow_loss":0.18,"loss":NaN}\n'
                          '{"samples":[{"ref":"CO","pred":"OC"}],"morgan_fts":0.8}')
    assert flow["latest"]["flow_loss"] == .18
    assert flow["latest"]["loss"] is None
    assert flow["summary"]["morgan_fts"] == .8
    assert flow["samples"][0]["pred"] == "OC"
    json.dumps(flow, allow_nan=False)


def test_m7_pipeline_epoch_progress_and_legacy_snapshot():
    row = dict(run="stage7_hybrid_v4", phase="deep", epoch=35, global_step=18000, planned_epochs=40,
               loss=.35, val_exact_256=.27, label_smoothing=0.,
               retention=dict(val_exact_256=.08, val_nll_256=.39))
    batch = dict(phase="deep", epoch=36, global_step=18100, batch=100, steps=240, loss=.3)
    output = f"""__GPU__
NVIDIA A800 80GB PCIe, 91, 21000, 81920, 61, 225
__TMUX__
m7_pipeline: 1 windows
__LOGS__
1780000000 4511 /root/autodl-tmp/t2s_work/logs/m7_pipeline.log
1780000000 2311 /root/autodl-tmp/t2s_work/logs/m7_hybrid_v4.log
__ACTIVE__
/root/autodl-tmp/t2s_work/logs/m7_hybrid_v4.log
__ROWS__
{json.dumps(row)}
{json.dumps(batch)}
__TAIL__
{json.dumps(batch)}
__CHECKPOINTS__
"""
    assert "m7_pipeline.log" in dash.SCAN and "m7_hybrid_v4" in dash.SCAN
    run = dash.parse_remote(output)["run"]
    assert run["running"] and run["name"] == "m7_hybrid_v4"
    assert len(run["history"]) == 1 and run["latest"]["label_smoothing"] == 0
    assert run["progress"]["total_batches"] == 240 and run["progress"]["epoch"] == 36
    assert run["summary"]["exact_match"] == .27 and run["summary"]["retention_exact"] == .08
    assert run["latest"]["retention_nll"] == .39
    snap = dict(run=dict(run, history=[row, batch], progress=None), tail=[json.dumps(batch)])
    restored = dash.merge_snapshot(None, snap)["run"]
    assert restored["progress"] == run["progress"] and restored["history"] == run["history"]
    combined = dict(snap, logs=[dict(path="/logs/m7_vae_large.log", mtime=1),
                                dict(path="/logs/m7_hybrid_v4.log", mtime=2)])
    combined["run"] = dict(run, name="m7_pipeline", history=[
        dict(run="stage7_vae_large", epoch=12), row, batch])
    isolated = dash.merge_snapshot(None, combined)["run"]
    assert isolated["name"] == "m7_hybrid_v4" and isolated["history"] == run["history"]
    resumed = dash.parse_log([json.dumps(row), json.dumps(dict(row, loss=.5))])
    assert len(resumed["history"]) == 1 and resumed["latest"]["loss"] == .5
    hard = dash.parse_log("phase=hard epoch=1 batch=1/51 loss=0.5")
    assert hard["phase"] == hard["progress"]["phase"] == "hard"
    scored = dash.parse_log(['{"phase":"mlp_baseline","epoch":10,"val_mse":0.5}',
                             '{"candidate":10,"val":{"morgan_fts":0.45,"val_mse":0.3}}'])
    assert scored["latest"]["morgan_fts"] == .45 and scored["latest"]["val_mse"] == .5
    corpus = dash.parse_log('{"paired_unique":180001}\n{"unlabeled_unique":400000}')
    assert corpus["summary"] == dict(paired_count=180001, unlabeled_count=400000)
    assert not corpus["history"]


def test_m7_partial_and_consolidated_validation_only(tmp_path):
    folder = tmp_path / "m7_1"
    folder.mkdir()
    overlap = dict.fromkeys(("val", "test_rdkit", "pcdes", "retention", "train_no_leak"), 0)
    corpus = dict(paired_count=212345, unlabeled_count=400000, vocab_size=201, oov=dict(token_rate=.01),
                  overlap=dict(paired=overlap, unlabeled=overlap))
    vae = dict(training_complete=True, history=[dict(epoch=12, val_exact_512=.91)],
               latent=dict(active_dims=1500), val_len256=dict(exact_match=.92), test=dict(exact_match=1.))
    (folder / "manifest.json").write_text(json.dumps(corpus))
    (folder / "vae_metrics.json").write_text(json.dumps(vae))
    runs = dash.load_artifacts(tmp_path)["runs"]
    assert runs["m7_corpus"]["complete"] and runs["m7_corpus"]["summary"]["overlaps"] == 0
    assert runs["m7_vae_large"]["summary"]["exact_match"] == .92
    assert runs["m7_vae_large"]["summary"]["active_dims"] == 1500
    assert "m7_1" not in runs

    def arm(n):
        return dict(count=512, exact_count=n, exact_match=n/512, sparse_morgan=.65, inchi_exact_count=n+1)

    hybrid = dict(training_complete=True, best_epoch=34, best_sha256="hybrid",
                  history=[dict(phase="deep", epoch=e, val_exact_256=x) for e, x in ((34, .3), (40, .2))],
                  leaders=dict(deep=dict(retention=dict(val_exact_256=.07))))
    banks = {k: dict(raw=arm(141), weighted=arm(158), oracle=arm(262), scorable_oracle=arm(254))
             for k in ("prefix8", "beam10", "beam16")}
    val = dict(count=512, split="val_len256", greedy=arm(132), prior_dropped=arm(127), banks=banks)
    align = dict(complete=True, val_len256={"t2m_r@1": .68, "m2t_r@1": .67}, online_bit_exact_rows=3274)
    mlp = dict(complete=True, val_512=dict(morgan_fts=.32, val_mse=.35, val_mse_full=.34),
               history=[dict(epoch=80, val_mse=.41, selection_val=dict(val_mse=.33, morgan_fts=.3))])
    evaluation = dict(validation_only=True, complete=True, best_sha256="hybrid", val_512=val)
    report = dict(corpus=corpus, vae=vae, hybrid=hybrid, align=align, mlp=mlp, evaluation=evaluation)
    path = folder / "metrics.json"
    path.write_text(json.dumps(report))
    runs = dash.load_artifacts(tmp_path)["runs"]
    assert runs["m7_mlp_v4"]["summary"]["val_mse"] == .34 and runs["m7_mlp_v4"]["latest"]["val_mse"] == .41
    assert runs["m7_align_v4"]["summary"]["m2t_r@1"] == .67
    assert runs["m7_hybrid_v4"]["summary"]["exact_match"] == .3
    assert runs["m7_hybrid_v4"]["summary"]["retention_exact"] == .07
    assert runs["m7_1"]["scope"] == "val_512" and runs["m7_1"]["complete"]
    assert runs["m7_1"]["summary"]["exact_count"] == 158
    assert runs["m7_1"]["banks"]["beam16"]["scorable_oracle"]["exact_count"] == 254
    assert not runs["m7_1"].get("pcdes")
    evaluation["best_sha256"] = "other"
    path.write_text(json.dumps(report))
    data = dash.load_artifacts(tmp_path)
    assert "m7_1" not in data["runs"] and "mismatch" in data["errors"][0]
    evaluation.update(best_sha256="hybrid", validation_only=False)
    path.write_text(json.dumps(report))
    assert "m7_1" not in dash.load_artifacts(tmp_path)["runs"]


def test_m72_folds_and_verifier_live_progress():
    folds = dash.parse_log([
        '{"run":"stage7_oof_A","phase":"deep","held_out":"A","planned_epochs":15}',
        '{"run":"stage7_oof_A","epoch":15,"loss":0.1}',
        '{"beam":10,"decoded":3072,"count":3072}',
        '{"run":"stage7_oof_B","phase":"deep","held_out":"B","planned_epochs":15}',
        '{"epoch":1,"batch":10,"steps":120,"loss":0.2}'])
    assert folds["held_out"] == "B" and "decoded" not in folds["summary"]
    assert folds["progress"]["total_batches"] == 120 and folds["planned_epochs"] == 15
    log = dash.parse_log([
        '{"run":"stage7_verifier_v2","arm":"smiles_only_v2","epoch":3,"loss":0.7}',
        '{"run":"stage7_verifier_v2","arm":"neuro_symbolic_v2","epoch":1,"loss":0.6}',
        '{"run":"stage7_verifier_v2","arm":"neuro_symbolic_v2","epoch":1,"loss":0.5}',
        '{"arm":"neuro_symbolic_v2","epoch":2,"batch":13,"steps":768}'])
    assert [(r["phase"], r["loss"]) for r in log["history"]] == [
        ("smiles_only_v2", .7), ("neuro_symbolic_v2", .5)]
    assert log["progress"]["phase"] == "neuro_symbolic_v2"
    assert log["progress"]["total_batches"] == 768


def test_m72_only_locked_predictions_and_verified_external_populations(tmp_path):
    folder = tmp_path / "m7_2"
    folder.mkdir()
    weights, metrics, external = (folder / name for name in
                                  ("weights.json", "metrics.json", "pcdes_zeroshot.json"))
    production = dict(single=dict(arm="control", width=16, b=.1, d=0.),
                      ensemble=dict(arm="smiles_only_v2", b=.1, d=.05))
    weights.write_text(json.dumps(dict(production=production)))
    sha = hashlib.sha256(weights.read_bytes()).hexdigest()

    def rows(n):
        return {key: dict(count=n, exact_count=i, exact_match=i/n,
                          inchi_exact_count=i+2, sparse_morgan=.3, fcd=1.25)
                for i, key in enumerate(("production_single", "ensemble", "neuro_symbolic_v2"))}

    def panel(n):
        recall = {f"{d}_r@{k}": k/20 for d in ("t2m", "m2t") for k in (1, 5, 10)}
        upper = dict(count=n, exact_count=10)
        return dict(generation=rows(n), retrieval=dict(count=n, **recall),
                    oracle=dict(single=upper, ensemble=upper))

    training = {arm: dict(history=[dict(epoch=1, loss=i)]) for i, arm in enumerate(dash.M72_ARMS)}
    report = dict(weights_sha256=sha, complete=True, production=production, training=training,
                  probe_hits=dict(production_single=0, ensemble=4),
                  test_len256=rows(3273), test_rdkit=rows(3300))
    metrics.write_text(json.dumps(report))
    data = dash.load_artifacts(tmp_path)
    run = data["runs"]["m7_2"]
    assert data["m7_version"] == 2 and not data["errors"]
    assert not run["complete"] and not run["pcdes"]
    assert run["summary"]["exact_count"] == 0 and run["scope"] == "test_len256"
    assert run["latest"]["smiles_only_loss"] == 0 and run["latest"]["neuro_symbolic_loss"] == 1
    assert run["chebi"]["test_rdkit"]["ensemble"]["inchi_exact_count"] == 3
    assert run["probe_hits"]["ensemble"] == 4 and run["production"]["single"]["width"] == 16
    pcdes = dict(weights_sha256=sha, complete=True, retuned=False,
                 paired_disjoint=panel(583), all_disjoint=panel(570))
    external.write_text(json.dumps(pcdes))
    report["pcdes_sha256"] = hashlib.sha256(external.read_bytes()).hexdigest()
    metrics.write_text(json.dumps(report))
    run = dash.load_artifacts(tmp_path)["runs"]["m7_2"]
    assert run["complete"] and run["pcdes"]["paired_disjoint"]["retrieval"]["m2t_r@10"] == .5
    assert run["pcdes"]["all_disjoint"]["generation"]["ensemble"]["sparse_morgan"] == .3
    assert run["pcdes"]["all_disjoint"]["oracle"]["ensemble"]["exact_count"] == 10
    external.write_text(json.dumps(dict(pcdes, all_disjoint=panel(583))))
    stale = dash.load_artifacts(tmp_path)
    assert "mismatch" in stale["errors"][0] and not stale["runs"]["m7_2"]["pcdes"]
    del report["pcdes_sha256"]
    metrics.write_text(json.dumps(report))
    assert "population" in dash.load_artifacts(tmp_path)["errors"][0]
    external.write_text(json.dumps(dict(pcdes, weights_sha256="old")))
    assert "mismatch" in dash.load_artifacts(tmp_path)["errors"][0]
    metrics.write_text(json.dumps(dict(report, test_rdkit=rows(3273))))
    assert "m7_2" not in dash.load_artifacts(tmp_path)["runs"]
    metrics.write_text(json.dumps(report))
    weights.write_text("{}")
    assert "m7_2" not in dash.load_artifacts(tmp_path)["runs"]


def test_m4_live_and_final(tmp_path):
    point = dict(epoch=5, val_exact_256=.2, val_valid_256=.99, val_morgan_256=.4, val_maccs_256=.5)
    live = dash.parse_log(json.dumps(point))
    assert live["summary"]["exact_match"] == .2
    assert live["latest"]["validity"] == .99
    (tmp_path / "m4").mkdir()
    (tmp_path / "m4/metrics.json").write_text(json.dumps(dict(history=[point], test=dict(exact_match=.3))))
    run = dash.load_artifacts(tmp_path)["runs"]["m4"]
    assert run["scope"] == "test" and run["summary"]["exact_match"] == .3
    assert run["history"][0]["morgan_fts"] == .4
    assert run["history"][0]["maccs_fts"] == .5


def test_m5_paired_evaluation(tmp_path):
    path = tmp_path / "m5_align/metrics.json"
    path.parent.mkdir()
    val, test = "val_len256", "test_len256"
    report = dict(history=[dict(epoch=25, phase="hard", **{"t2m_r@1": .6})],
                  val_len256={"t2m_r@1": .6}, val_512={"v2": {"exact_match": .9}})
    path.write_text(json.dumps(report))
    assert not dash.load_artifacts(tmp_path)["runs"]["m5_align"]["complete"]

    def retrieval(n, r1):
        return dict(full={"count": n, "t2m_r@1": r1, "t2m_r@5": .9, "t2m_r@10": .94,
                          "m2t_r@1": .65, "m2t_r@5": .91, "m2t_r@10": .95},
                    retrieval_64={"t2m_r@1": .99})

    def beam(n, exact):
        return dict(v1=dict(count=n, exact_match=.15), v2_fixed=dict(count=n, exact_match=exact),
                    v2=dict(count=n, exact_match=.17), sweep=[{"exact_match": 1}],
                    fixed_weights=dict(lm=.25, align=1, mbr=.5), weights=dict(lm=.1, align=1, mbr=.5))

    report.update(retrieval={"v2": {val: retrieval(3274, .6), test: retrieval(3273, .61)}},
                  beam={val: beam(512, .16), test: beam(3273, .14)},
                  mlp_v1={val: dict(count=3274, latent_mse=.44, morgan_fts=.30, exact_match=.01)},
                  mlp_v2={val: dict(count=3274, latent_mse=.42, morgan_fts=.31, exact_match=.02),
                          "history": [{"epoch": 60, "val_mse": .4}]})
    path.write_text(json.dumps(report))
    run = dash.load_artifacts(tmp_path)["runs"]["m5_align"]
    assert run["complete"] and run["scope"] == val
    assert run["summary"]["t2m_r@1"] == .6 and "exact_match" not in run["summary"]
    assert run["latest"]["epoch"] == 25
    data = run["m5"]
    assert data["retrieval"][test] == report["retrieval"]["v2"][test]["full"]
    assert data["beam"][val]["v1"]["count"] == 512
    assert data["beam"][test]["v2_fixed"]["exact_match"] == .14
    assert data["beam"][test]["v2"]["exact_match"] == .17
    assert data["weights"]["fixed"] == dict(lm=.25, align=1, mbr=.5)
    assert data["weights"]["tuned"] == dict(lm=.1, align=1, mbr=.5)
    assert data["mlp"]["v1"]["latent_mse"] == .44
    assert data["mlp"]["v2"] == report["mlp_v2"][val]


def test_m5_hybrid_independent_of_alignment(tmp_path):
    path = tmp_path / "m5_hybrid/metrics.json"
    path.parent.mkdir()
    path.write_text(json.dumps(dict(test_len256={"exact_match": .2}, test_rdkit={"exact_match": .1})))
    runs = dash.load_artifacts(tmp_path)["runs"]
    assert "m5_align" not in runs
    assert runs["m5_hybrid"]["scope"] == "test_len256"
    assert runs["m5_hybrid"]["summary"]["exact_match"] == .2


def test_hybrid_v2_phase_local_progress():
    rows = [
        '{"phase":"broad","epoch":1,"loss":0.8,"planned_epochs":2,"val_exact_256":0.04}',
        '{"phase":"broad","epoch":2,"loss":0.7,"planned_epochs":2,"val_exact_256":0.08}',
        '{"phase":"deep","planned_epochs":45}',
        'phase=deep epoch=1 batch=100/204 loss=0.54',
    ]
    run = dash.parse_log(rows)
    assert run["phase"] == "deep" and run["planned_epochs"] == 45
    assert run["progress"]["phase"] == "deep" and run["progress"]["epoch"] == 1
    assert run["summary"]["eval_phase"] == "broad" and run["summary"]["exact_match"] == .08
    assert dash.parse_log(rows[-1])["progress"]["phase"] == "deep"
    rows.append('{"phase":"deep","epoch":1,"loss":0.54,"val_morgan_256":0.45,"amp_skips":1}')
    rows.append('{"leaders":{"deep":{"epoch":1}},"global_step":2468}')
    run = dash.parse_log(rows)
    assert not run["progress"] and run["best_epoch"] == 1
    assert [(r["phase"], r["epoch"]) for r in run["history"]] == [("broad", 1), ("broad", 2), ("deep", 1)]
    assert run["latest"]["morgan_fts"] == .45 and run["latest"]["amp_skips"] == 1


def test_hybrid_v2_benchmark_scopes(tmp_path):
    folder = tmp_path / "m5_hybrid"
    folder.mkdir()
    path, external = folder / "metrics.json", folder / "pcdes_zeroshot.json"
    history = [dict(phase="broad", epoch=1, val_exact_256=.03, planned_epochs=2),
               dict(phase="deep", epoch=1, val_exact_256=.07, loss=.65, planned_epochs=45)]
    report = dict(history=history, best_epoch=1, best_sha256="abc")
    path.write_text(json.dumps(report))

    def load():
        return dash.load_artifacts(tmp_path)["runs"]["m5_hybrid"]

    run = load()
    assert not run["complete"] and run["summary"]["exact_match"] == .07
    assert run["planned_epochs"] == 45 and run["latest"]["phase"] == "deep"
    for scope, n in (("test_len256", 3273), ("test_rdkit", 3300)):
        report[scope] = {arm: dict(count=n, exact_count=i, exact_match=i/n)
                         for i, arm in enumerate(("greedy", "beam8_raw", "beam8_weighted",
                                                  "beam10_raw", "beam10_weighted"))}
    report["test"] = report["test_len256"]["beam10_weighted"]
    path.write_text(json.dumps(report))
    run = load()
    assert not run["complete"] and not run["pcdes"]
    assert run["scope"] == "test_len256" and run["summary"]["exact_match"] == 4/3273
    assert run["chebi"]["test_rdkit"]["beam10_weighted"]["exact_match"] == 4/3300
    assert run["summary"]["loss"] == .65

    def pcdes(n):
        retrieval = {v: {f"{direction}_r@{k}": k/n for direction in ("t2m", "m2t") for k in (1, 5, 10)}
                     for v in ("v1", "v2")}
        generation = {k: dict(count=n, exact_match=1/n, morgan_fts=.25)
                      for k in ("m4b", "greedy", "beam10_raw", "beam10_weighted")}
        return dict(count=n, retrieval=retrieval, generation=generation)

    benchmark = dict(best_sha256="abc", paired_disjoint=pcdes(100), all_disjoint=pcdes(80))
    external.write_text(json.dumps(benchmark))
    run = load()
    assert run["complete"] and run["summary"]["exact_match"] == 4/3273
    assert run["pcdes"]["paired_disjoint"]["generation"]["m4b"]["exact_match"] == .01
    assert run["pcdes"]["all_disjoint"]["retrieval"]["v2"]["m2t_r@10"] == .125
    benchmark["all_disjoint"] = dict(count=0, retrieval={}, generation={})
    external.write_text(json.dumps(benchmark))
    assert load()["complete"] and not load()["pcdes"]["all_disjoint"]["generation"]
    benchmark["best_sha256"] = "wrong-checkpoint"
    external.write_text(json.dumps(benchmark))
    assert not load()["pcdes"] and not load()["complete"]
    assert "checkpoint mismatch" in dash.load_artifacts(tmp_path)["errors"][0]
    benchmark.update(best_sha256="abc", metrics_sha256="wrong-report")
    external.write_text(json.dumps(benchmark))
    assert not load()["pcdes"] and "metrics mismatch" in dash.load_artifacts(tmp_path)["errors"][0]


def test_m6_archived_hybrid_is_validation_only(tmp_path):
    path = tmp_path / "m6_1/metrics.json"
    path.parent.mkdir()
    def bank(n):
        return {key: dict(count=512, exact_count=v, exact_match=v/512)
                for key, v in (("raw", n-5), ("weighted", n), ("oracle", n+100))}

    report = dict(complete=True, validation_only=True, prior_lineage="m5_v2",
                  hybrid=dict(best_epoch=30, history=[dict(phase="deep", epoch=30, val_exact_256=.1)]),
                  val_512=dict(banks=dict(prefix8=bank(150), beam10=bank(154), beam16=bank(153))))
    path.write_text(json.dumps(report))
    run = dash.load_artifacts(tmp_path)["runs"]["m6_1"]
    assert run["scope"] == "val_512" and run["complete"] and run["best_epoch"] == 30
    assert run["summary"]["exact_match"] == 154/512 and run["latest"]["exact_match"] == .1
    assert run["banks"]["beam16"]["oracle"]["exact_count"] == 253
    assert not run.get("chebi") and not run.get("pcdes")


def test_m62_keeps_production_and_matched_controls_separate(tmp_path):
    folder = tmp_path / "m6_2"
    folder.mkdir()
    weights = folder / "weights.json"
    weights.write_text('{"width":10,"arm":"control"}')
    seal = hashlib.sha256(weights.read_bytes()).hexdigest()
    arms = ("greedy", "raw", "control", "smiles_only", "neuro_symbolic", "oracle")

    def rows(n):
        return {arm: dict(count=n, exact_count=i, exact_match=i/n) for i, arm in enumerate(arms)}

    training = {arm: dict(history=[dict(epoch=1, loss=i)]) for i, arm in enumerate(arms[3:5])}
    report = dict(weights_sha256=seal, complete=True, production=dict(arm="control", width=10, b=.1, d=0),
                  training=training, val_512=dict(beam10=rows(512), beam16=rows(512)),
                  test_len256=rows(3273), test_rdkit=rows(3300))
    (folder / "metrics.json").write_text(json.dumps(report))
    data = dash.load_artifacts(tmp_path)["runs"]["m6_2"]
    assert not data["complete"] and not data["pcdes"]
    assert data["summary"]["exact_match"] == 2/3273 and data["scope"] == "test_len256"
    assert data["chebi"]["test_rdkit"]["smiles_only"]["exact_match"] == 3/3300
    assert data["banks"]["beam16"]["neuro_symbolic"]["exact_match"] == 4/512
    assert data["latest"]["smiles_only_loss"] == 0 and data["latest"]["neuro_symbolic_loss"] == 1
    external = folder / "pcdes_zeroshot.json"
    pcdes = dict(weights_sha256=seal, complete=True, paired_disjoint=dict(generation=rows(583)),
                 all_disjoint=dict(generation=rows(570)))
    external.write_text(json.dumps(pcdes))
    data = dash.load_artifacts(tmp_path)["runs"]["m6_2"]
    assert data["complete"] and data["summary"]["exact_match"] == 2/3273
    assert data["pcdes"]["all_disjoint"]["generation"]["neuro_symbolic"]["exact_match"] == 4/570
    assert data["pcdes"]["paired_disjoint"]["generation"]["oracle"]["exact_match"] == 5/583
    pcdes["weights_sha256"] = "different-lock"
    external.write_text(json.dumps(pcdes))
    stale = dash.load_artifacts(tmp_path)
    assert not stale["runs"]["m6_2"]["pcdes"] and "weights mismatch" in stale["errors"][0]
    weights.write_text("{}")
    assert "m6_2" not in dash.load_artifacts(tmp_path)["runs"]


def test_artifacts(tmp_path):
    def save(rel, value):
        path = tmp_path / rel
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps(value), encoding="utf-8")

    save("m0/data_stats.json", {"splits": {"train": {"clean": 42}}})
    save("m1/metrics.json", {
        "history": [{"epoch": 1, "val_exact_512": .5}],
        "val_all": {"exact_match": .4, "maccs_fts": .78, "validity": .94},
        "val_len256": {"exact_match": .45},
        "failures": [{"ref": "CC", "pred": "C", "ref_len": 2}],
    })
    save("m1_v2/v1_diag.json", {"latent": {"mu_std": .45, "active_dims": 83}})
    save("new_model/metrics.json", {"retrieval": {"R@1": .12}})
    data = dash.load_artifacts(tmp_path)
    assert data["m0"]["splits"]["train"]["clean"] == 42
    assert not data["errors"]
    assert set(data["runs"]) == {"m1", "new_model"}
    m1 = data["runs"]["m1"]
    assert m1["scope"] == "val_all" and m1["summary"]["exact_match"] == .4
    assert m1["history"][0]["exact_match"] == .5
    assert m1["summary"]["active_dims"] == 83 and m1["samples"][0]["ref_len"] == 2
    assert data["runs"]["new_model"]["summary"]["t2m_r@1"] == .12
    (tmp_path / "m1_v2/metrics.json").write_text("{", encoding="utf-8")
    data = dash.load_artifacts(tmp_path)
    assert "m1" in data["runs"] and "m1_v2" in data["errors"][0]


def test_remote_single_command_and_stale_recovery(tmp_path, monkeypatch):
    output = """__GPU__
Tesla T4, 97, 5912, 15360, 70, 63.4
__TMUX__
stage1_vae_v2: 1 windows
__LOGS__
1780000000 541 /content/t2s_work/logs/stage1_vae_v2.log
__ACTIVE__
/content/t2s_work/logs/stage1_vae_v2.log
__ROWS__
Phase B: 60 epochs, 26015 samples
{"epoch":6,"loss":0.16}
__TAIL__
{"epoch":6,"loss":0.16}
epoch=7 batch=120/1600 loss=0.14
__CHECKPOINTS__
-rw-r--r-- 1 root root 100M latest.pt
"""
    calls = []

    def ssh(cmd, **kwargs):
        calls.append((cmd, kwargs))
        if len(calls) == 2:
            raise subprocess.TimeoutExpired(cmd, 20)
        if len(calls) == 3:
            return subprocess.CompletedProcess(cmd, 255, stderr=(
                "[colab] Already-active SSH session (HTTP 429): another client\n"
                "kex_exchange_identification: Connection closed by remote host\n"))
        return subprocess.CompletedProcess(cmd, 0, stdout=output.replace("\n", "\r\n"))

    monkeypatch.setattr(dash.subprocess, "run", ssh)
    t = dash.Telemetry(tmp_path)
    t.refresh()
    first = t.snapshot()["colab"]
    assert first["online"] and first["last_ok_at"]
    assert len(calls) == 1 and calls[0][1]["timeout"] == 20
    assert calls[0][0][:-1] == ["wsl", "-e", "ssh", "-n", "-o", "BatchMode=yes",
                                "-o", "ConnectTimeout=10", "colab"]
    data = first["last_ok_data"]
    assert data["gpu"]["util_pct"] == 97 and data["logs"][0]["size"] == 541
    assert data["run"]["running"] and len(data["run"]["history"]) == 1
    assert data["run"]["progress"]["phase"] == "B"
    t.refresh()
    stale = t.snapshot()["colab"]
    assert not stale["online"] and "timed out" in stale["error"]
    assert stale["last_ok_data"] == data and stale["last_ok_at"] == first["last_ok_at"]
    t.refresh()
    busy = t.snapshot()["colab"]
    assert "429" in busy["error"] and not busy["online"] and busy["last_ok_data"] == data
    t.refresh()
    assert t.snapshot()["colab"]["online"] and not t.snapshot()["colab"]["error"]


def test_snapshot_during_busy_ssh(tmp_path, monkeypatch):
    path = tmp_path / "live_colab.json"
    base = dict(gpu={"name": "T4", "util_pct": 70}, tmux=[], tail=[],
                run=dict(dash.parse_log('{"epoch":1,"loss":1}'), name="stage1_vae_v2"))
    monkeypatch.setattr(dash, "fetch_remote", lambda: base)
    t = dash.Telemetry(tmp_path)
    snap = dict(gpu={"util_pct": 98}, tmux=["stage1_vae_v2"],
                log="Phase B: 60 epochs\nepoch=3 batch=10/100 loss=0.1",
                history=[{"phase": "B", "epoch": 2, "val_exact_512": .65}])
    path.write_text(json.dumps(snap), encoding="utf-8")
    os.utime(path, (100, 100))
    t.refresh()
    first = t.snapshot()["colab"]
    assert not first["snapshot_at"] and first["last_ok_data"]["gpu"]["util_pct"] == 70

    def busy():
        raise RuntimeError("HTTP 429")

    monkeypatch.setattr(dash, "fetch_remote", busy)
    t.refresh()
    c = t.snapshot()["colab"]
    assert not c["online"] and c["snapshot_at"] and c["last_ok_at"] == first["last_ok_at"]
    merged = c["last_ok_data"]
    assert merged["gpu"] == {"name": "T4", "util_pct": 98}
    assert merged["run"]["running"] and merged["run"]["progress"]["phase"] == "B"
    assert merged["run"]["summary"]["exact_match"] == .65
    assert merged["tail"] == snap["log"].splitlines()
    assert first["last_ok_data"]["run"]["latest"]["epoch"] == 1
    path.write_text("{", encoding="utf-8")
    t.refresh()
    assert t.snapshot()["colab"]["last_ok_data"] == merged
    assert "live_colab.json" in t.snapshot()["local"]["errors"]
    path.unlink()
    monkeypatch.setattr(dash, "fetch_remote", lambda: base)
    t.refresh()
    assert t.snapshot()["colab"]["online"] and not t.snapshot()["colab"]["snapshot_at"]


def test_rolling_snapshot_tail():
    line = '{"phase":"B","epoch":3,"loss":0.25}'
    first = dash.merge_snapshot(None, dict(tmux=["stage1_vae_v2"], tail=[line]))
    second = dash.merge_snapshot(first, dict(tail=[line, '{"epoch":4,"loss":0.2}']))
    assert second["run"]["name"] == "stage1_vae_v2"
    assert [r["epoch"] for r in second["run"]["history"]] == [3, 4]
    assert second["run"]["latest"]["phase"] == "B"


def test_newer_nested_snapshot(tmp_path, monkeypatch):
    monkeypatch.setattr(dash, "fetch_remote", lambda: dict(gpu={"name": "T4"}))
    t = dash.Telemetry(tmp_path)
    t.refresh()
    path = tmp_path / "live_colab.json"
    path.write_text(json.dumps(dict(active_log="/logs/stage1_vae_v2.log",
                                    run={"history": [{"epoch": 5, "loss": .3}]})), encoding="utf-8")
    stamp = time.time() + 5
    os.utime(path, (stamp, stamp))
    t.refresh()
    c = t.snapshot()["colab"]
    assert c["online"] and c["snapshot_at"]
    assert c["last_ok_data"]["run"]["name"] == "stage1_vae_v2"
    assert c["last_ok_data"]["run"]["latest"]["loss"] == .3


def test_offline_http(tmp_path, monkeypatch):
    def no_ssh():
        raise AssertionError("offline mode must not use SSH")

    monkeypatch.setattr(dash, "fetch_remote", no_ssh)
    t = dash.Telemetry(tmp_path, interval=300, remote=False)
    with dash.DashboardServer(("127.0.0.1", 0), t) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()

        def request(path, method="GET"):
            conn = HTTPConnection(*server.server_address, timeout=3)
            try:
                conn.request(method, path)
                res = conn.getresponse()
                assert res.status == 200
                body = res.read().decode()
                if path == "/":
                    assert res.getheader("Content-Type") == "text/html; charset=utf-8"
                    return body
                assert res.getheader("Content-Type") == "application/json"
                return json.loads(body)
            finally:
                conn.close()

        try:
            html = request("/")
            assert '<html lang="zh-CN">' in html and '<meta charset="utf-8">' in html
            for label in ("T2S-Text2Smiles · 实时训练看板", "立即刷新", "数据与防泄露",
                          "化学空间基线", "化学空间升级", "SciBERT 跨模态对齐",
                          "MLP 直接映射基线", "魔改 DiT/SiT 潜流生成", "远程终端日志",
                          "精确重建率 (Exact Match)", "指纹相似度 (Morgan FTS)",
                          "M5-1 · 难负样本对齐评估", "Stage 2 v2 · 双向检索", "M4-B · Beam=8 重排",
                          "v2 固定权重", "v2 验证集调权", "Stage 3A · MLP 直接映射", "MSE ↓",
                          "M5-2 · Hybrid v2 混合解码", "混合预训练", "ChEBI-20 微调",
                          "ChEBI-20 · Beam=10 三信号加权", "PCDes · 外部零样本生成",
                          "PCDes · 外部零样本检索", "PCDes · 再排除无标签预训练集",
                          "M6-1B · Hybrid v3 验证", "M6-2 · 验证器对照", "仅 SMILES 对照",
                          "RDKit 神经符号", "ChEBI-20 · 锁定测试", "PCDes · 零样本迁移", "A800 已连接",
                          "M7-1 · A800 扩展训练", "分子去重与防泄漏", "Hybrid v4 · 保留面板 R",
                          "先验消融与候选重排", "可评分上限", "ChEBI 测试集与 PCDes 继续封存",
                          "M7-2 · 单模型与双骨干集成", "PCDes · BiomedBERT 双向检索", "手写探针",
                          "选择 M7-2 ChEBI-20 评估范围", "稀疏 Morgan", "RDKit 神经符号 v2",
                          "C 盘剩余", "E 盘剩余", "Colab 已连接", "重连中",
                          "Colab SSH 被训练监控占用 (HTTP 429)，已保留本地与缓存数据"):
                assert label in html
            assert "https://" not in html and "<script src" not in html
            assert "化学先验与文本融合" in html and "Beam=8 三信号加权" in html
            assert request("/health") == {"status": "ok"}
            state = request("/api/state")
            assert not state["colab"]["enabled"] and not state["colab"]["error"]
            rev = state["revision"]
            assert request("/api/refresh", "POST") == {"triggered": True}
            deadline = time.monotonic() + 3
            while t.snapshot()["revision"] <= rev and time.monotonic() < deadline:
                time.sleep(.01)
            refreshed = request("/api/state")
            assert refreshed["revision"] > rev and refreshed["colab"]["error"] is None
            assert set(refreshed["disks"]) == {"C:", "E:"}
        finally:
            server.shutdown()
            thread.join()
    assert not t.thread.is_alive()
