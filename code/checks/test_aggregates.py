import json
from collections import Counter
from math import ceil, fsum, isclose
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import t

from rv_niches.agreement import compare
from rv_niches.programmes import Record

EVIDENCE = Path(__file__).parents[2] / "evidence"
RESULTS = EVIDENCE / "observed"


def observed(name: str) -> Record:
    result: Record = json.loads((RESULTS / (name + ".json")).read_text())
    return result


def test_seven_accessions_and_selected_totals() -> None:
    inventory = json.loads((EVIDENCE / "geo_files.json").read_text())
    by_series = Counter(
        item["file"].split("_")[0] for item in inventory if item["file"].startswith("GSE")
    )
    assert len(by_series) == 7
    assert set(by_series.values()) == {2}
    bulk = observed("bulk")
    studies = bulk["studies"]
    for series, item in bulk["sample_flow"].items():
        tissues = {
            row["tissue"]: row["metadata"]["selected"]
            for k, row in studies.items()
            if k.startswith(series)
        }
        assert tissues == item["selected_by_tissue"]
        assert sum(tissues.values()) + sum(item["excluded"].values()) == item["deposited"]
    assert set(k.split("_")[0] for k in studies) == set(by_series) - {"GSE345643"}
    assert sum(item["metadata"]["selected"] for item in studies.values()) == bulk["n_samples"]
    assert sum(item["tissue"] == "LV" for item in studies.values()) == 2
    for key, item in studies.items():
        n = sum(item["metadata"]["groups"].values())
        assert item["metadata"]["selected"] == n
        if key.startswith("GSE133402"):
            assert item["standardization_samples"] == 2 * n
        else:
            assert item["standardization_samples"] == n


def test_gene_coverage_disjointness() -> None:
    for study in observed("bulk")["studies"].values():
        for entry in study["programmes"].values():
            summary = entry["coverage"]
            present = set(summary["present"])
            absent = set(summary["absent"])
            invariant = set(entry["constant_genes"])
            assert not (present & absent)
            assert invariant.issubset(present)
            assert summary["count"] == len(present)
            assert entry["scored_genes"] == len(present - invariant)
    panel = observed("panel")["programme_coverage"]
    for key in ("matrix", "hypoxia", "macrophage"):
        assert set(panel["lipid"]["present"]).isdisjoint(panel[key]["present"])


def test_welch_from_stored_group_statistics() -> None:
    for study in observed("bulk")["studies"].values():
        for entry in study["programmes"].values():
            stats = entry["statistics"]
            pairs = (
                stats["contrasts"].values() if "contrasts" in stats else [stats["last_minus_first"]]
            )
            for pair in pairs:
                x = pair["exposed"]
                y = pair["reference"]
                delta = x["mean"] - y["mean"]
                assert pair["difference"] == pytest.approx(delta)
                vx = x["sd"] ** 2 / x["n"]
                vy = y["sd"] ** 2 / y["n"]
                df = (vx + vy) ** 2 / (vx**2 / (x["n"] - 1) + vy**2 / (y["n"] - 1))
                prob = 2 * t.sf(abs(delta) / np.sqrt(vx + vy), df=df)
                assert pair["welch_p"] == pytest.approx(prob, abs=1e-12)


def test_stage_weighting_from_distinct_summaries() -> None:
    atlas = observed("panel")
    profile = observed("spatial")["profile"]
    consistency = []
    for entries in (profile["subtypes"], profile["stage"]["lipid"]["groups"]):
        totals = sum(d["n"] for d in entries.values())
        assert totals == atlas["myeloid"]
        consistency.append(fsum(row["mean"] * row["n"] for row in entries.values()))
    assert consistency[0] == pytest.approx(consistency[1])
    assert sum(atlas["stage_counts"].values()) == atlas["cells"]
    assert sum(atlas["major_counts"].values()) == atlas["cells"]
    high = sum(round(d["high_percent"] * d["n"] / 100) for d in profile["subtypes"].values())
    assert high == sum(row["selected"] for row in profile["thresholds"])


def test_pooled_odds_and_paired_orientation() -> None:
    evidence = observed("spatial")
    for name, niche in evidence["niches"].items():
        table = niche["all"]["binary"]
        expected = np.zeros((2, 2), dtype=int)
        means = []
        for row in niche["donors"]["by_section_in_minus_out"]:
            expected += np.array(row["binary"]["counts"])
            means.append(row["continuous"]["difference"])
        np.testing.assert_array_equal(expected, table["counts"])
        assert expected.sum() == evidence["profile"]["cells"]
        a, b, c, d = expected.ravel()
        assert table["odds_ratio"] == pytest.approx(a * d / (b * c))
        paired = niche["donors"]["paired"]
        sign = 1 if name == "activated" else -1
        assert paired["positive"] == sum(sign * value > 0 for value in means)
        assert paired["median"] == pytest.approx(sign * np.median(means))
        assert paired["n"] == len(means)
        assert sum(r["n_inside"] for r in niche["stages"].values()) == a + b


def test_holdout_partitions_match_niche_sections() -> None:
    summary = observed("models")
    spatial = observed("spatial")["niches"]["activated"]["donors"]["by_section_in_minus_out"]
    expected = observed("settings")["reported"]
    records = summary["folds"]
    assert len(records) == expected["folds"]
    assert len({entry["fold"] for entry in records}) == len(records)
    assert Counter(row["stage"] for row in records) == {"NF": 3, "pRV": 3, "RVF": 3}
    for fold, site in zip(records, spatial, strict=True):
        fit = fold["training"]["slin_gat"]
        assert fold["stage"] == site["stage"]
        assert fold["fold"] == site["fold"]
        assert fit["held_n"] == site["n_inside"] + site["n_outside"]
        assert fit["fit_n"] + fit["held_n"] == summary["cells"]
        assert len(fit["loss_by_epoch"]) == expected["epochs"]
        assert np.isfinite(fit["loss_by_epoch"]).all()
        assert fit["updates"] == expected["epochs"] * ceil(fit["fit_n"] / expected["batch_size"])
        ratio = (fit["fit_n"] - fit["fit_positive"]) / fit["fit_positive"]
        assert fit["positive_weight"] == pytest.approx(ratio, rel=1e-6)


def test_brier_and_attention_pooled_by_node_count() -> None:
    results = observed("models")
    records = results["folds"]
    sizes = [row["training"]["slin_gat"]["held_n"] for row in records]
    assert sum(sizes) == results["cells"]
    for method, pooled in results["pooled"].items():
        weighted = sum(
            n * fold["performance"][method]["brier"] for n, fold in zip(sizes, records, strict=True)
        )
        assert pooled["brier"] == pytest.approx(weighted / sum(sizes))
    for group in ("high", "low", "all"):
        total = sum(row[group] for row in results["attention"].values())
        assert isclose(total, 1.0, abs_tol=1e-6)
        weights = []
        for size, row in zip(sizes, records, strict=True):
            high = round(size * row["prevalence"])
            weights.append({"high": high, "low": size - high, "all": size}[group])
        for cell_class, shares in results["attention"].items():
            allocation = [row["attention"][cell_class][group] for row in records]
            assert np.average(allocation, weights=weights) == pytest.approx(shares[group])


def test_comparisons_are_fresh_and_directional() -> None:
    result = compare(RESULTS, EVIDENCE / "printed_values.json")
    assert result == observed("agreement")
    totals: Counter[str] = Counter()
    for group in result["comparisons"].values():
        for row in group.values():
            totals[row["status"]] += 1
            if "difference" in row:
                expected = float(row["printed"])
                assert row["difference"] == pytest.approx(row["observed"] - expected)
                matches = abs(row["difference"]) <= row["tolerance"]
                assert (row["status"] == "PASS") == matches
    assert totals == result["totals"]


def test_figures_use_computed_data() -> None:
    panels = observed("panels")
    spatial = observed("spatial")
    model = observed("models")
    means = spatial["profile"]["subtypes"]
    for label, value in zip(
        panels["figure1"]["subtypes"], panels["figure1"]["mean_scores"], strict=True
    ):
        assert value == means[label]["mean"]
    for name, deltas in panels["figure2"]["differences"].items():
        groups = spatial["niches"][name]["stages"]
        assert deltas == [groups[g]["continuous"]["difference"] for g in ("NF", "pRV", "RVF")]
    curve = panels["figure3"]
    assert curve["auroc"] == [model["pooled"][key]["auroc"] for key in curve["methods"]]
    assert curve["held_auroc"] == [
        row["performance"]["slin_gat"]["auroc"] for row in model["folds"]
    ]
    for file in ("myeloid.png", "niches.png", "folds.png"):
        png = (RESULTS / file).read_bytes()
        assert png[:8] == b"\x89PNG\r\n\x1a\n"
        width = int.from_bytes(png[16:20], "big")
        height = int.from_bytes(png[20:24], "big")
        assert width > 2000 and height > 750


def test_capture_coverage_and_label_overlap() -> None:
    panel = observed("panel")
    review = panel["capture_review"]
    totals = review["totals"]
    table = review["regions"]
    files = json.loads((EVIDENCE / "geo_files.json").read_text())
    regional = [row["file"] for row in files if row["file"].startswith("GSM")]
    assert len(table) == panel["capture_regions"]
    assert len(regional) == 2 * len(table)
    accessions = {r["accession"] for r in table}
    assert accessions == {filename.partition("_")[0] for filename in regional}
    assert totals["cells"] == panel["cells"]
    assert totals["sections"] == panel["sections"]
    for key, value in totals.items():
        assert value == sum(row[key] for row in table)
    for stage, count in panel["stage_counts"].items():
        assert count == sum(row["stages"].get(stage, 0) for row in table)
    for row in table:
        names = [name for name in regional if name.startswith(row["accession"] + "_")]
        assert sum(name.endswith("ambient_corrected_matrix.h5") for name in names) == 1
        assert sum(name.endswith("cells_stats.csv.gz") for name in names) == 1
        shared = row["shared_centroids"]
        assert row["stats_rows"] == shared + row["unmatched_stats_centroids"]
        assert row["cells"] == shared + row["unmatched_atlas_centroids"]
        assert shared == row["major_label_conflicts"] + row["major_label_agreements"]
        assert (row["shared_label_equality"] == "FAIL") == bool(row["major_label_conflicts"])
        assert row["counts_equal"] == "PASS"


def test_bulk_and_spatial_inputs_cover_the_series() -> None:
    project = EVIDENCE.parent
    from rv_niches.acquisition import download_plan
    from rv_niches.storage import selected_files

    catalogue = EVIDENCE / "geo_files.json"
    plan = download_plan(project / "dataset_urls.txt", catalogue)
    grouped = {}
    for scope in ("bulk", "spatial"):
        entries = selected_files(catalogue, scope, False)
        grouped[scope] = {row["file"] for row in entries}
        for row in entries:
            filename = row["file"]
            series = filename.split("_")[0]
            assert plan[filename].endswith("/" + filename)
            assert "/" + series + "/" in plan[filename]
            assert len(bytes.fromhex(row["sha256"])) == 32 and row["bytes"] > 0
    assert grouped["bulk"].isdisjoint(grouped["spatial"])
    panel = observed("panel")
    flow = observed("bulk")["sample_flow"]
    assert {s.partition("_")[0] for s in grouped["spatial"]} == {panel["accession"]}
    assert {s.partition("_")[0] for s in grouped["bulk"]} == set(flow)
    extended = selected_files(catalogue, "spatial", True)
    assert {row["file"] for row in extended} == set(plan) - grouped["bulk"]
    for series in flow:
        assert series + "_series_matrix.txt.gz" in grouped["bulk"]


def test_human_stage_and_anova_from_group_moments() -> None:
    from scipy.special import fdtrc

    assays = observed("bulk")["studies"]
    review = observed("human_review")
    for series, programmes in review["checks"].items():
        study = assays[series]
        for name, check in programmes.items():
            assert check["samples"] == study["metadata"]["selected"]
            assert max(check["absolute_error"].values()) < review["absolute_tolerance"]
            assert check["status"] == "PASS"
            data = study["programmes"][name]
            stats = data["statistics"]
            rows = list(stats["groups"].values())
            n = sum(row["n"] for row in rows)
            grand = fsum(row["mean"] * row["n"] for row in rows) / n
            within = fsum((r["n"] - 1) * r["sd"] ** 2 for r in rows)
            between = fsum(r["n"] * (r["mean"] - grand) ** 2 for r in rows)
            k = len(rows)
            fstat = (between / (k - 1)) / (within / (n - k))
            assert stats["anova_p"] == pytest.approx(fdtrc(k - 1, n - k, fstat))
            assert data["overall"]["mean"] == pytest.approx(grand)
            assert data["overall"]["sd"] ** 2 == pytest.approx((within + between) / (n - 1))
            assert stats["last_minus_first"]["difference"] == pytest.approx(
                rows[-1]["mean"] - rows[0]["mean"]
            )


def test_animal_contrasts_sum_across_genes() -> None:
    bulk = observed("bulk")["studies"]
    independent = observed("rodent_review")
    human = observed("human_review")["checks"]
    assert set(bulk) - set(human) == set(independent["studies"])
    for study, report in independent["studies"].items():
        assay = bulk[study]
        assert report["samples"] == assay["metadata"]["selected"]
        for name, comparisons in report["programmes"].items():
            original = assay["programmes"][name]
            statistics = original["statistics"]
            assert statistics["reference_label"] == report["reference"]
            assert set(statistics["contrasts"]) == set(comparisons)
            for label, contrast in comparisons.items():
                reference = statistics["contrasts"][label]
                genes = contrast["gene_contributions"]
                assert len(genes) == original["scored_genes"]
                assert set(genes) == set(original["coverage"]["present"]) - set(
                    original["constant_genes"]
                )
                assert fsum(genes.values()) == pytest.approx(reference["difference"])
                assert contrast["welch_p"] == pytest.approx(reference["welch_p"])
                assert max(contrast["absolute_errors"].values()) < independent["tolerance"]
                assert contrast["status"] == "PASS"


def test_lung_exposures_pool_by_sample_count() -> None:
    studies = observed("rodent_review")["studies"]
    lung = studies["GSE283567_lung_IM"]
    samples = observed("bulk")["studies"]["GSE283567_lung_IM"]["metadata"]["groups"]
    total = samples["D4"] + samples["D14"]
    assert total + samples[lung["reference"]] == lung["samples"]
    for arms in lung["programmes"].values():
        for gene, value in arms["both_exposures"]["gene_contributions"].items():
            expected = (
                fsum(samples[arm] * arms[arm]["gene_contributions"][gene] for arm in ("D4", "D14"))
                / total
            )
            assert value == pytest.approx(expected)


def test_paired_ventricles_share_scaling_population() -> None:
    studies = observed("bulk")["studies"]
    chambers = [studies["GSE133402_" + key] for key in ("LV", "RV")]
    assert chambers[0]["metadata"]["groups"] == chambers[1]["metadata"]["groups"]
    for name in chambers[0]["programmes"]:
        rows = [s["programmes"][name] for s in chambers]
        assert rows[0]["coverage"] == rows[1]["coverage"]
        assert rows[0]["constant_genes"] == rows[1]["constant_genes"]
        total = fsum(v["overall"]["mean"] * v["overall"]["n"] for v in rows)
        assert abs(total) < 1e-10


def test_all_section_edges_and_graph_inputs() -> None:
    report = observed("section_review")
    panel = observed("panel")
    models = observed("models")
    config = observed("settings")["reported"]
    sections = report["sections"]
    assert len(sections) == panel["sections"]
    assert sum(s["tissue_cells"] for s in sections) == panel["cells"]
    assert sum(s["focal_cells"] for s in sections) == report["once_held_out"] == models["cells"]
    for section, fold in zip(sections, models["folds"], strict=True):
        assert section["stage"] == fold["stage"]
        assert section["fold"] == fold["fold"]
        n = fold["training"]["slin_gat"]["held_n"]
        assert n == section["focal_cells"]
        local = section["neighbourhood"]
        assert local["edges"] == 30 * n
        assert local["different_targets"] == local["cross_section_edges"] == 0
        assert 30 <= local["distinct_neighbours"] <= section["tissue_cells"]
        assert 0 < local["median_radius_15"] <= local["median_radius_30"]
        assert max(local["max_errors"].values()) < report["tolerance"]
        design = section["inputs"]
        assert design["edges"] == config["neighbours"] * n
        assert design["label_errors"] == 0
        assert design["neighbour_width"] == len(panel["major_counts"]) + 2
        assert max(design["absolute_errors"].values()) < report["tolerance"]
        assert section["status"] == "PASS"


def test_comparator_information_sets() -> None:
    spatial = observed("spatial")
    panel = observed("panel")
    own = len(spatial["profile"]["subtypes"]) + 2
    major = len(panel["major_counts"])
    folds = observed("models")["folds"]
    for section, fold in zip(observed("section_review")["sections"], folds, strict=True):
        design = section["inputs"]
        widths = design["comparator_widths"]
        assert set(widths) == set(fold["performance"]) - {"slin_gat"}
        assert design["focal_width"] == widths["self"] == own
        assert widths["composition"] == major + 1
        assert widths["fair"] == widths["mlp"] == major + own + 2
        assert widths["subtype"] > widths["fair"]


def test_realised_thresholds_by_section() -> None:
    spatial = observed("spatial")
    sections = observed("section_review")["sections"]
    thresholds = spatial["profile"]["thresholds"]
    for i, (section, threshold) in enumerate(zip(sections, thresholds, strict=True)):
        quartiles = section["quartiles"]
        assert quartiles["errors"] == 0
        assert quartiles["lipid_high"] == ceil(section["focal_cells"] / 4)
        assert threshold["selected"] == quartiles["above_boundary"] + quartiles["ties_selected"]
        assert quartiles["ties_selected"] <= quartiles["ties_available"]
        for name, niche in quartiles["niches"].items():
            reference = spatial["niches"][name]
            group = reference["donors"]["by_section_in_minus_out"][i]
            assert niche["lipid_overlap"] == group["binary"]["counts"][0][0]
            assert niche["selected"] == group["n_inside"]
            assert niche["at_boundary"] == reference["thresholds"][i]["tied_at_q75"]
            assert niche["threshold"] == pytest.approx(reference["thresholds"][i]["q75"])


def test_batch_derivatives_and_state_continuation() -> None:
    report = observed("batch_review")
    models = observed("models")
    config = observed("settings")["reported"]
    for step, fold in zip(report["folds"], models["folds"], strict=True):
        fit = fold["training"]["slin_gat"]
        assert step["fold"] == fold["fold"]
        assert step["first_batch"] == step["second_batch"] == config["batch_size"]
        assert step["fit_size"] == fit["fit_n"]
        assert step["positive_training"] == fit["fit_positive"]
        assert 0 < step["positive_first_batch"] < step["first_batch"]
        assert step["mean_loss"] > 0 and np.isfinite(step["mean_loss"])
        assert step["max_moment_error"] < report["tolerance"]
        assert set(step["gradient_errors"]) == set(step["update_norms"]) == set(step["adam_errors"])
        for key in ("gradient_errors", "adam_errors", "absolute_errors"):
            assert max(step[key].values()) < report["tolerance"]
        assert min(step["update_norms"].values()) > 0
        assert all(value == 0 for value in step["continuation"].values())
        assert step["status"] == "PASS"


def test_pooled_metrics_and_fold_scores() -> None:
    estimates = observed("models")
    verified = observed("independent")["model_metrics"]
    thresholds = verified["tolerances"]
    assert verified["once_held_out"] == estimates["cells"]
    for metric, value in verified["pooled"].items():
        error = abs(value - estimates["pooled"]["slin_gat"][metric])
        assert error < thresholds["pooled"]
        assert error == pytest.approx(verified["absolute_errors"][metric])
    assert verified["max_attention_error"] < thresholds["attention"]
    for row, fold in zip(verified["folds"], estimates["folds"], strict=True):
        assert row["samples"] == fold["training"]["slin_gat"]["held_n"]
        assert max(row["absolute_errors"].values()) < thresholds["fold"]
        assert row["steps"] == [fold["training"]["slin_gat"]["updates"]]
    areas = [f["performance"]["slin_gat"]["auroc"] for f in estimates["folds"]]
    assert [min(areas), max(areas)] == estimates["held_auroc_range"]
    for key, change in estimates["graph_minus_fair"].items():
        assert change == pytest.approx(
            estimates["pooled"]["slin_gat"][key] - estimates["pooled"]["fair"][key]
        )


def test_observed_ties_and_overlap_limits() -> None:
    groups = observed("tie_analysis")["results"]
    sections = observed("section_review")["sections"]
    for stage, niches in groups.items():
        current = [s for s in sections if stage == "all" or s["stage"] == stage]
        entries = [s["quartiles"] for s in current]
        uncertain = [q for q in entries if q["ties_available"] > q["ties_selected"]]
        for name, details in niches.items():
            estimates = details["binary"]
            assert estimates["sections_with_ambiguous_labels"] == len(uncertain)
            assert estimates["cells_at_ambiguous_cutoffs"] == sum(
                q["ties_available"] for q in uncertain
            )
            inside = sum(q["niches"][name]["selected"] for q in entries)
            high = sum(q["lipid_high"] for q in entries)
            joint = sum(q["niches"][name]["lipid_overlap"] for q in entries)
            assert estimates["inside_count"] == inside
            assert estimates["fixed_positive_count"] == high
            assert estimates["selected_overlap"] == joint
            lower, upper = estimates["overlap_bounds"]
            assert lower <= joint <= upper
            assert lower - 1e-8 <= estimates["expected_overlap"] <= upper + 1e-8
            assert 0 <= estimates["probability_of_enrichment"] <= 1
            n = sum(s["focal_cells"] for s in current)
            assert n == estimates["n"]
            for overlap, ratio in zip((lower, upper), estimates["attainable_or"], strict=True):
                first = overlap / (inside - overlap)
                second = (high - overlap) / (n - inside - high + overlap)
                assert ratio == pytest.approx(first / second)
            if not uncertain:
                assert lower == upper == joint
                assert estimates["sd_overlap"] == pytest.approx(0)


def test_leave_one_donor_out_continuous_effects() -> None:
    groups = observed("tie_analysis")["results"]
    spatial = observed("spatial")["niches"]
    for stage, niches in groups.items():
        for name, summary in niches.items():
            donors = spatial[name]["donors"]["by_section_in_minus_out"]
            selected = [d["continuous"] for d in donors if stage == "all" or d["stage"] == stage]
            record = spatial[name]["all"] if stage == "all" else spatial[name]["stages"][stage]
            full = record["continuous"]["difference"]
            assert summary["continuous_difference"] == pytest.approx(full)
            effects = summary["without_each_section"]
            assert len(effects) == len(selected)
            for index, actual in enumerate(effects):
                kept = selected[:index] + selected[index + 1 :]
                means = {}
                for population in ("exposed", "reference"):
                    values = [pair[population] for pair in kept]
                    size = sum(item["n"] for item in values)
                    total = fsum(item["mean"] * item["n"] for item in values)
                    means[population] = total / size
                assert actual == pytest.approx(means["exposed"] - means["reference"])
            assert sum(effect * full < 0 for effect in effects) == summary["sign_reversals"]


def test_spatial_normalisation_against_full_library() -> None:
    panel = observed("panel")
    checks = observed("independent")
    normalization = checks["normalization"]
    assert normalization["entries"] == panel["cells"]
    assert set(normalization["features"]) == set(panel["programme_coverage"]["lipid"]["present"])
    assert normalization["maximum_absolute_error"] <= normalization["tolerance"]
    assert normalization["status"] == "PASS"
    for entry in panel["programme_coverage"].values():
        assert entry["raw_sd"] > 0
        assert entry["raw_mean"] >= 0
        assert entry["count"] == len(set(entry["present"]))
        assert not set(entry["present"]).intersection(entry["absent"])
    spatial = checks["neighbours"]
    assert spatial["edge_mismatches"] == 0
    assert spatial["maximum_absolute_error"] <= spatial["tolerance"]
    assert spatial["edges_checked"] % panel["sections"] == 0
    assert spatial["status"] == "PASS"


def test_study_units_match_assay_selection() -> None:
    study = json.loads((EVIDENCE / "study.json").read_text())
    series = study["series"]
    bulk = observed("bulk")["sample_flow"]
    spatial = observed("panel")
    assert set(series) == set(bulk) | {spatial["accession"]}
    for key, record in series.items():
        if key == spatial["accession"]:
            assert record["unit"] == "cells"
            assert record["selected"] == spatial["cells"]
        else:
            assert record["unit"] == "samples"
            assert record["selected"] == sum(bulk[key]["selected_by_tissue"].values())
