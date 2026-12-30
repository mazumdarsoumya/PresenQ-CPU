"""LaTeX tables, number macros and the evidence map, generated from saved results only.

python -m presenq_cpu.reporting.paper_tables results/development paper/extended
"""
import csv
import hashlib
import json
import sys
from pathlib import Path

NAMES = {"majority": "Majority class", "audio_lr": "Audio, LR", "audio_svm": "Audio, SVM", "visual_lr": "Visual, LR",
         "visual_svm": "Visual, SVM", "early_lr": "Early fusion, LR", "early_svm": "Early fusion, SVM",
         "late_mean": "Late fusion, mean", "late_reliability": "Late fusion, reliability"}
SHORT = {"audio_lr": "Audio", "visual_lr": "Visual", "early_lr": "Early", "late_mean": "Late mean", "late_reliability": "Late reliability"}
ABL = {"mfcc": "MFCC", "pros": "Prosody", "bs": "Facial expression", "pose": "Head pose", "gaze": "Gaze", "temporal": "Temporal functionals"}


def read(p):
    return list(csv.DictReader(open(p)))


def tex(path, spec, head, body):
    path.write_text("\\begin{tabular}{" + spec + "}\n\\hline\\noalign{\\smallskip}\n" + " & ".join(head) + " \\\\\n\\noalign{\\smallskip}\\hline\\noalign{\\smallskip}\n"
                    + "\n".join(" & ".join(r) + " \\\\" for r in body) + "\n\\hline\n\\end{tabular}\n")


def main(root, paper):
    root, out = Path(root), Path(paper) / "tables"
    out.mkdir(parents=True, exist_ok=True)
    pipe = root / "pipeline"
    main_ = {r["system"]: r for r in read(pipe / "metrics_clean.csv")}
    pilot = {r["system"]: r for r in read(root / "pilot/classification_metrics.csv")}      # OpenFace files, for comparison only
    cpu = read(pipe / "end_to_end_benchmark.csv")
    f = lambda r, k, n=3: f"{float(r[k]):.{n}f}"
    ci = lambda r: f"[{f(r, 'ci_low')}, {f(r, 'ci_high')}]"
    tex(out / "systems.tex", "lcccccc", ["System", "Macro F1", "95\\% interval", "Accuracy", "MCC", "ECE", "OpenFace F1"],
        [[n, f(main_[k], "macro_f1"), ci(main_[k]), f(main_[k], "accuracy"), f(main_[k], "mcc"), f(main_[k], "ece") if main_[k]["ece"] else "--", f(pilot[k], "macro_f1")] for k, n in NAMES.items()])
    pv = lambda p: f"{float(p):.3f}" if float(p) >= 0.001 else "$<$0.001"
    front = {r["a"].removeprefix("mediapipe_"): r for r in read(pipe / "front_end_comparison.csv")}
    plan = read(pipe / "statistical_comparisons.csv")
    assert [(r["a"], r["b"]) for r in plan] == [("early_lr", "audio_lr"), ("early_lr", "visual_lr"), ("late_mean", "early_lr"), ("late_reliability", "late_mean")]
    assert float(plan[0]["p_holm"]) < 0.001
    tex(out / "cpu.tex", "lcccccc", ["Frames", "Cores", "p50 ms", "p95 ms", "RTF", "Worst RTF", "Peak MB"],
        [["All" if r["stride"] == "1" else "Every 4th", r["cores"], f(r, "p50_ms", 0), f(r, "p95_ms", 0), f(r, "real_time_factor", 2), f(r, "worst_clip_rtf", 2), f(r, "peak_rss_mb", 0)] for r in cpu if r["cores"] != "2"])
    rob = {"snr20": {r["system"]: r for r in read(pipe / "metrics_snr20.csv")}, "stride4": {r["system"]: r for r in read(pipe / "metrics_stride4.csv")}}
    aware, comb = ({r["system"]: r for r in read(root / f"{x}/summary.csv")} for x in ("noise_aware", "noise_combined"))
    rows = [("Visual only", "visual", "visual"), ("Early, clean training", "early_clean", "early_clean"), 
            ("Early, noisy training", "early_mixed", "early_noisy"), ("Quality gate, noisy training", "gate_mixed", None), ("Early, modality dropout", "early_dropout", "early_dropout"), ("Early, noisy training and dropout", None, "early_combined")]
    tex(out / "noise_training.tex", "lccccc", ["System", "Clean", "Noise set 1", "Noise set 2", "No audio", "No video"],
        [[n, f(aware[a] if a else comb[b], "clean"), f(aware[a], "unseen_noise_mean") if a else "--"] + ([f(comb[b], k) for k in ("new", "missing_audio", "missing_visual")] if b else ["--"] * 3) for n, a, b in rows])
    t = lambda name, clips, r: [name, clips, f"${float(r['mean_diff']):+.3f}$", f"{r['actors_better']}/18", pv(r["p_holm"])]
    one, two = read(root / "noise_aware/planned_comparisons.csv"), read(root / "noise_combined/planned_comparisons.csv")
    assert [(r["a"], r["b"]) for r in one] == [("gate_mixed", "visual"), ("gate_mixed", "early_mixed"), ("early_mixed", "early_clean"), ("gate_clean", "reliability_clean")]
    assert [(r["a"], r["b"]) for r in two] == [("new: early_combined", "new: visual"), ("new: early_combined", "new: early_noisy"), ("clean: early_combined", "clean: early_noisy"), ("clean: early_combined", "clean: early_clean")]
    tex(out / "noise_tests.tex", "llccc", ["Comparison", "Clips", "Difference", "Actors better", "Holm $p$"],
        [t(n, "Set 1", r) for n, r in zip(("Gate, noisy training vs visual", "Gate vs early, both noisy training", "Early: noisy vs clean training", "Gate vs reliability, clean training"), one)]
        + [t(n, c, r) for n, c, r in zip(("Combined vs visual", "Combined vs noisy training", "Combined vs noisy training", "Combined vs clean training"), ("Set 2", "Set 2", "Clean", "Clean"), two)])
    extra = {(r["a"], r["b"]): r for r in read(root / "noise_combined/exploratory_comparisons.csv")}
    lead, ctrl = extra["new: early_noisy", "new: visual"], extra["clean: early_dropout", "clean: control_clean_x3"]
    gate = {r["condition"]: r for r in read(root / "noise_aware/gate_weight_on_audio.csv")}
    abl = lambda k: f(main_["early_lr_without_" + k], "macro_f1")
    per = read(pipe / "per_actor_snr20.csv")
    wins = sum(float(r["late_reliability"]) > float(r["late_mean"]) for r in per)
    full, quarter = (next(r for r in cpu if r["stride"] == s and r["cores"] == "1") for s in ("1", "4"))
    video = sum(float(r["video_decode_and_face_ms"]) for r in cpu if r["stride"] == "1") / sum(float(r["mean_ms"]) for r in cpu if r["stride"] == "1")
    diag = {r["condition"]: r for r in read(root / "noise_diagnosis/scores.csv")}
    trim = {r["quantity"]: r for r in read(root / "noise_diagnosis/levels_and_trimming.csv")}
    d = lambda name, key: (name, "diagnosis", f(diag[key], "macro_f1"))
    seal = read(root / "../historical_holdout/scores.csv")
    sf = lambda s, m="macro_f1": next(float(r[m]) for r in seal if r["system"] == s and r["condition"] == "clean")
    sn = lambda s: [float(r["macro_f1"]) for r in seal if r["system"] == s and r["condition"] != "clean"]
    assert len(sn("visual")) == 18
    snm = lambda s: sum(sn(s)) / 18
    order = (("Audio", "audio"), ("Visual", "visual"), ("Early, clean training", "early_clean"), ("Early, noisy training", "early_noisy"), ("Early, modality dropout", "early_dropout"), ("Late fusion, mean", "late_mean"), ("Late fusion, reliability", "late_reliability"))
    tex(out / "sealed_scores.tex", "lcccc", ["System", "Clean", "Accuracy, clean", "Noise, mean", "Noise, worst"],
        [[n, f"{sf(k):.3f}", f"{sf(k, 'accuracy'):.3f}", f"{snm(k):.3f}", f"{min(sn(k)):.3f}"] for n, k in order])
    sc, sp = read(root / "../historical_holdout/comparisons.csv"), read(root / "../historical_holdout/per_actor.csv")
    assert [(r["kind"], r["clips"], r["a"], r["b"]) for r in sc] == [("test", "noise", "early_noisy", "early_clean"), ("test", "clean", "early_clean", "audio"), ("estimate", "noise", "early_noisy", "visual"), ("estimate", "clean", "early_clean", "visual")]
    names = ("Noise: noisy vs clean", "Clean: early vs audio", "Noise: noisy vs visual", "Clean: early vs visual")
    tex(out / "sealed_tests.tex", "l" + "c" * (len(sp) + 1), ["Comparison"] + [r["actor"] for r in sp] + ["Mean [95\\% interval]"],
        [[n] + [f"${float(q[r['clips'] + ': ' + r['a']]) - float(q[r['clips'] + ': ' + r['b']]):.3f}$" for q in sp]
         + [f"${float(r['mean_difference']):.3f}$ [${float(r['t_low']):.3f}$, ${float(r['t_high']):.3f}$]"] for n, r in zip(names, sc)])
    pre = {r["system"]: r for r in read(root / "w2v2/main/summary.csv")}
    wide = {r["system"]: r for r in read(root / "w2v2/wide/summary.csv")}
    wins_, more = read(root / "w2v2/main/planned_comparisons.csv"), {(r["a"], r["b"]): r for r in read(root / "w2v2/main/exploratory_comparisons.csv")}
    assert [(r["a"], r["b"]) for r in wins_] == [("clean: w2v2_early_clean", "clean: ours_early_clean"), ("noise: w2v2_early_noisy", "noise: ours_early_noisy"), ("clean: w2v2_early_clean", "clean: visual"), ("noise: w2v2_early_noisy", "noise: visual")]
    kept = [k for k in pre if k != "ours_mean_noisy"]
    shift = max(abs(float(wide[k][c]) - float(pre[k][c])) for k in kept if "early" in k for c in ("clean", "noise"))
    group = lambda t: [["\\multicolumn{7}{l}{\\emph{" + t + "}}"]]
    line = lambda n, k: [[n] + [f(pre[k], c) for c in ("clean", "noise_20db", "noise_10db", "noise_0db", "noise", "worst")]]
    tex(out / "speech.tex", "lcccccc", ["System", "Clean", "20 dB", "10 dB", "0 dB", "Mean", "Worst"],
        line("Visual only", "visual") + group("Our audio features") + line("Audio, noisy tr.", "ours_audio_noisy") + line("Early, clean tr.", "ours_early_clean") + line("Early, noisy tr.", "ours_early_noisy")
        + line("Late mean, noisy tr.", "ours_mean_noisy") + line("Late reliability, noisy tr.", "ours_reliability_noisy") + group("wav2vec 2.0 features") + line("Audio, clean tr.", "w2v2_audio_clean")
        + line("Audio, noisy tr.", "w2v2_audio_noisy") + line("Early, clean tr.", "w2v2_early_clean") + line("Early, noisy tr.", "w2v2_early_noisy"))
    cost = {(r["front_end"], r["cores"]): r for r in read(root / "w2v2/audio_stage_cost.csv")}
    level = lambda s, db: sum(float(r["macro_f1"]) for r in seal if r["system"] == s and r["condition"].endswith(f"_{db}")) / 6
    above = sum(a > b for a, b in zip(sn("early_noisy"), sn("visual")))
    ahead = {r["condition"]: r for r in read(root / "w2v2/main/macro_f1_by_condition.csv")}
    sim = {(r["comparison"], r["effect"]): f"{100 * float(r['share_one_sided_p05']):.0f}" for r in read(root / "../historical_holdout/design/power.csv")}
    err = {(r["clips"], r["system"], r["emotion"]): r for r in read(root / "error_analysis/f1_by_emotion.csv")}
    emo = ("neutral", "calm", "happy", "sad", "angry", "fearful", "disgust", "surprised")
    said = {(r["clips"], r["system"], r["emotion"]): f"{100 * float(r['share_of_predictions']):.0f}" for r in read(root / "error_analysis/prediction_share.csv")}
    mixed = {(r["clips"], r["system"], r["portrayed"], r["predicted"]): f"{100 * float(r['share_of_portrayed']):.0f}" for r in read(root / "error_analysis/confusions.csv")}
    tex(out / "emotions.tex", "lcccccccc", ["Early fusion"] + [e.capitalize() for e in emo],
        [[n] + [f"{float(err[k, y, e]['f1']):.2f}" for e in emo] for n, k, y in (("Vision alone", "clean", "visual"), ("Clean clips, clean tr.", "clean", "ours_early_clean"), ("Noise, clean tr.", "noise", "ours_early_clean"), ("Noise, noisy tr.", "noise", "ours_early_noisy"),
                                                                                  ("wav2vec, clean tr.", "noise", "w2v2_early_clean"), ("wav2vec, noisy tr.", "noise", "w2v2_early_noisy"))])
    assert all(float(err["noise", "ours_early_noisy", e]["f1"]) > float(err["noise", "visual", e]["f1"]) for e in emo)
    assert [e for e in emo if float(err["noise", "ours_early_clean", e]["f1"]) > float(err["noise", "visual", e]["f1"])] == ["fearful"]
    vals = [("EarlyF", "pipeline", f(main_["early_lr"], "macro_f1")),
            ("EarlyAcc", "pipeline", f"{100 * float(main_['early_lr']['accuracy']):.1f}"), ("AudioF", "pipeline", f(main_["audio_lr"], "macro_f1")),
            ("VisualF", "pipeline", f(main_["visual_lr"], "macro_f1")),
            ("VsAudio", "tests", f(plan[0], "mean_diff")), ("VsAudioN", "tests", plan[0]["actors_better"]), ("VsVisual", "tests", f(plan[1], "mean_diff")), ("VsVisualN", "tests", plan[1]["actors_better"]), ("VsVisualP", "tests", f(plan[1], "p_holm")),
            ("LateP", "tests", f(plan[2], "p_holm")), ("WeightP", "tests", f(plan[3], "p_holm")), ("FrontVisP", "front", f(front["visual_lr"], "p_holm")), ("FrontEarlyP", "front", f(front["early_lr"], "p_holm")),
            ("LateECE", "pipeline", f(main_["late_mean"], "ece")), ("EarlyECE", "pipeline", f(main_["early_lr"], "ece")),
            ("OpenEarlyF", "openface", f(pilot["early_lr"], "macro_f1")), ("OpenVisualF", "openface", f(pilot["visual_lr"], "macro_f1")),
            ("ClipMs", "benchmark", f(full, "p50_ms", 0)), ("ClipRTF", "benchmark", f(full, "real_time_factor", 2)),
            ("VideoShare", "benchmark", f"{100 * video:.0f}"), ("ModelKB", "benchmark", f(full, "classifier_kb", 0)), ("FaceMB", "benchmark", f(full, "face_model_mb", 1)),
            ("NoiseEarly", "noise", f(rob["snr20"]["early_lr"], "macro_f1")), ("NoiseMean", "noise", f(rob["snr20"]["late_mean"], "macro_f1")),
            ("NoiseRel", "noise", f(rob["snr20"]["late_reliability"], "macro_f1")), ("NoiseAudio", "noise", f(rob["snr20"]["audio_lr"], "macro_f1")),
            ("NoiseWins", "noise_actors", str(wins)), ("QuarterF", "stride4", f(rob["stride4"]["early_lr"], "macro_f1")),
            d("DiagTwenty", "snr20"), d("DiagLimits", "snr20_clean_limits"),
            d("DiagMatched", "trained at 20 dB, tested at 20 dB"), d("DiagEge", "eGeMAPS clean"), d("DiagEgeNoise", "eGeMAPS snr20"),
            ("DiagShare", "diagnosis", f"{100 * float(diag['snr20']['share_of_most_predicted_class']):.0f}"),
            ("AblFace", "pipeline", abl("bs")), ("AblPose", "pipeline", abl("pose")), ("AblMfcc", "pipeline", abl("mfcc")),
            ("AwareClean", "aware", f(aware["early_clean"], "unseen_noise_mean")), ("AwareNoisy", "aware", f(aware["early_mixed"], "unseen_noise_mean")), ("AwareNoisyCI", "aware", f"{f(aware['early_mixed'], 'ci_low')} to {f(aware['early_mixed'], 'ci_high')}"),
            ("DropOnClean", "aware", f(aware["early_dropout"], "clean")),
            ("GateHigh", "gate", f(gate["clean"], "gate_mixed", 2)), ("GateLow", "gate", f(gate["PCAFETER_0"], "gate_mixed", 2)),
            ("NewClean", "combined", f(comb["early_clean"], "new")), ("NewNoisy", "combined", f(comb["early_noisy"], "new")), ("NewWorst", "combined", f(comb["early_noisy"], "worst_new")),
            ("LeadDiff", "comb_tests", f(lead, "mean_diff")), ("LeadWins", "comb_tests", lead["actors_better"]), ("LeadP", "comb_tests", f(lead, "p_holm")),
            ("CtrlDiff", "comb_tests", f(ctrl, "mean_diff")), ("CtrlP", "comb_tests", f(ctrl, "p_holm")),
            ("SealVisual", "sealed", f"{sf('visual'):.3f}"), ("SealNoisyClean", "sealed", f"{sf('early_noisy'):.3f}"),
            ("SealNoiseNoisy", "sealed", f"{snm('early_noisy'):.3f}"), ("SealWorst", "sealed", f"{min(sn('early_noisy')):.3f}"),
            ("SealGain", "sealed_tests", f(sc[0], "mean_difference")), ("SealFusion", "sealed_tests", f(sc[1], "mean_difference")),
            ("SealP", "sealed_tests", f(sc[0], "p_one_sided")), ("SealPTwo", "sealed_tests", f(sc[0], "p_two_sided")),
            ("SealVisNoise", "sealed_tests", f"{f(sc[2], 'mean_difference')} (95\\,\\% interval {f(sc[2], 't_low')} to {f(sc[2], 't_high')})"), ("SealVisClean", "sealed_tests", f"{f(sc[3], 'mean_difference')} (${f(sc[3], 't_low')}$ to {f(sc[3], 't_high')})"),
            ("SealTwenty", "sealed", f"{level('early_noisy', 20):.3f}"), ("SealTen", "sealed", f"{level('early_noisy', 10):.3f}"), ("SealZero", "sealed", f"{level('early_noisy', 0):.3f}"), ("SealAbove", "sealed", str(above)),
            ("SimNoise", "sealed_design", sim["noise: noisy training vs visual", "as observed"]), ("SimClean", "sealed_design", sim["clean: early vs visual", "as observed"]),
            ("PreClean", "speech", f(pre["w2v2_early_clean"], "clean")), ("PreAcc", "speech", f"{100 * float(pre['w2v2_early_clean']['clean_accuracy']):.1f}"), ("PreCleanNoise", "speech", f(pre["w2v2_early_clean"], "noise")), ("PreNoise", "speech", f(pre["w2v2_early_noisy"], "noise")),
            ("PreNoiseCI", "speech", f"{f(pre['w2v2_early_noisy'], 'noise_low')} to {f(pre['w2v2_early_noisy'], 'noise_high')}"), ("OurCleanNoise", "speech", f(pre["ours_early_clean"], "noise")), ("OurNoise", "speech", f(pre["ours_early_noisy"], "noise")),
            ("PreWorst", "speech", f(pre["w2v2_early_noisy"], "worst")), ("OurAtWorst", "speech_cond", f(ahead["PRESTO_0"], "ours_early_noisy")),
            ("PreGain", "speech_tests", f(wins_[0], "mean_diff")), ("PreGainNoise", "speech_tests", f(wins_[1], "mean_diff")), ("PreLeast", "speech_tests", str(min(int(r["actors_better"]) for r in wins_))),
            ("PreRemedy", "speech_more", f(more["noise: w2v2_early_noisy", "noise: w2v2_early_clean"], "mean_diff")),
            ("RelP", "speech_more", f(more["noise: ours_early_noisy", "noise: ours_reliability_noisy"], "p_holm")), ("MeanP", "speech_more", f(more["noise: ours_early_noisy", "noise: ours_mean_noisy"], "p_holm")),
            ("WideShift", "speech_wide", f"{shift:.3f}"),
            ("OurMs", "audio_cost", f(cost["ours", "1"], "p50_ms", 0)), ("PreMs", "audio_cost", f(cost["w2v2", "1"], "p50_ms", 0)), ("PreMsFour", "audio_cost", f(cost["w2v2", "4"], "p50_ms", 0)), ("PreRTF", "audio_cost", f(cost["w2v2", "1"], "real_time_factor", 2)), ("PreMB", "audio_cost", f"{float(cost['w2v2', '1']['peak_rss_mb']):,.0f}"),
            *((n, "errors_share", said["noise", y, e]) for n, y, e in (("CalmShare", "ours_early_clean", "calm"), ("FearShare", "ours_early_clean", "fearful"), ("AudioFearShare", "ours_audio_clean", "fearful"), ("PreSadShare", "w2v2_early_clean", "sad"), ("CalmShareNoisy", "ours_early_noisy", "calm"), ("PreSadShareNoisy", "w2v2_early_noisy", "sad"))),
            *((n, "errors_pairs", mixed[k, y, a, b]) for n, k, y, a, b in (("NeuSad", "clean", "ours_early_clean", "neutral", "sad"), ("NeuCalmNoise", "noise", "ours_early_clean", "neutral", "calm"))),
            ("WorstRTF", "benchmark", f(full, "worst_clip_rtf", 2))]
    assert min(ahead, key=lambda c: float(ahead[c]["w2v2_early_noisy"])) == "PRESTO_0"
    assert [c for c in ahead if float(ahead[c]["w2v2_early_noisy"]) < float(ahead[c]["visual"])] == ["PRESTO_0"]
    assert all(float(r["ours_early_noisy"]) > float(r["visual"]) for r in ahead.values())
    (out / "numbers.tex").write_text("".join(f"\\newcommand{{\\{n}}}{{{v}}}\n" for n, _, v in vals))
    where = {"pipeline": "pipeline/metrics_clean.csv", "tests": "pipeline/statistical_comparisons.csv", "front": "pipeline/front_end_comparison.csv", "openface": "pilot/classification_metrics.csv", "benchmark": "pipeline/end_to_end_benchmark.csv",
             "noise": "pipeline/metrics_snr20.csv", "noise_actors": "pipeline/per_actor_snr20.csv", "stride4": "pipeline/metrics_stride4.csv", "sealed_design": "../historical_holdout/design/power.csv", "speech": "w2v2/main/summary.csv", "speech_cond": "w2v2/main/macro_f1_by_condition.csv", "speech_tests": "w2v2/main/planned_comparisons.csv",
             "speech_more": "w2v2/main/exploratory_comparisons.csv", "speech_wide": "w2v2/wide/summary.csv", "audio_cost": "w2v2/audio_stage_cost.csv", "errors_share": "error_analysis/prediction_share.csv", "errors_pairs": "error_analysis/confusions.csv",
             "aware": "noise_aware/summary.csv", "gate": "noise_aware/gate_weight_on_audio.csv", "combined": "noise_combined/summary.csv", "comb_tests": "noise_combined/exploratory_comparisons.csv",
             "sealed": "../historical_holdout/scores.csv", "sealed_tests": "../historical_holdout/comparisons.csv",
             "diagnosis": "noise_diagnosis/scores.csv", "levels": "noise_diagnosis/levels_and_trimming.csv"}
    commit = lambda p: json.loads((root / p).read_text())["git_commit"]
    code = {**{k: commit("../historical_holdout/manifest.json") for k in ("sealed", "sealed_tests")}, **{k: commit("noise_aware/manifest.json") for k in ("aware", "gate")}, **{k: commit("noise_combined/manifest.json") for k in ("combined", "comb_tests")},
            "openface": commit("pilot/manifest.json"), **{k: commit("error_analysis/manifest.json") for k in ("errors_share", "errors_pairs")}, "sealed_design": "simulation, see docs/protocol/SEALED_TEST_PLAN.md", **{k: commit("w2v2/main/manifest.json") for k in ("speech", "speech_cond", "speech_tests", "speech_more", "speech_wide", "audio_cost")}, "diagnosis": commit("noise_diagnosis/manifest.json"), "levels": commit("noise_diagnosis/manifest.json")}
    with open(out / "evidence_map.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["macro_in_paper", "value", "result_file", "sha256", "code_commit"])
        for n, s, v in vals:
            w.writerow([n, v, f"{root}/{where[s]}", hashlib.sha256((root / where[s]).read_bytes()).hexdigest(), code.get(s, commit("pipeline/manifest_clean.json"))])


if __name__ == "__main__":
    main(*sys.argv[1:3])
