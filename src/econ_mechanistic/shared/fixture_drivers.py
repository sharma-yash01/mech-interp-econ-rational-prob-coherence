"""Isolated step entry points for validating the mechanistic workflow on fixtures."""
from collections import defaultdict
from pathlib import Path
import argparse
import sys

import numpy as np
import torch

from econ_interp.shared.analysis.bootstrap import interval
from econ_interp.shared.config_data import parse_data
from econ_interp.shared.guards import Blocked
from econ_interp.shared.io import digest, file_hash, read_json, write_json
from econ_interp.shared.paths import package_root
from econ_mechanistic.shared.interventions import LiveInterventions, Site


class Fixture:
    def __init__(self, config, output, root):
        # Resolve once so the containment checks below and at replay compare real paths.
        output, root = Path(output).resolve(), Path(root).resolve()
        if config.get("purpose") != "fixture" or output.is_relative_to(root/"prereg"):
            raise Blocked("Mechanistic fixture drivers require fixture inputs and isolated outputs")
        if output.is_relative_to(root) and not output.is_relative_to(root/"reports/fixtures"):
            raise Blocked("Inside the package, fixture output belongs in reports/fixtures")
        self.config = config
        self.root = root
        if 'job2' in config:
            from econ_mechanistic.shared.fixture_job2 import validate_bundle
            validate_bundle(config)
        self.output = output
        self.gates = parse_data((root/"config/gates.yaml").read_bytes())
        self.policy = parse_data((root/"config/scientific-spec.yaml").read_bytes())
        self.repetitions = config["fixture_bootstrap_repetitions"]
        import transformers
        # Tiny random decoders of each registered architecture; Qwen2 unless declared.
        self.architecture = config.get("architecture", "qwen2")
        classes = {"qwen2": "Qwen2", "qwen3": "Qwen3", "gemma2": "Gemma2", "llama": "Llama", "olmo3": "Olmo3"}
        if self.architecture not in classes:
            raise Blocked("Unregistered fixture architecture")
        name = classes[self.architecture]
        specification = getattr(transformers, name+"Config")(**config["model"])
        specification._attn_implementation = "eager"
        with torch.random.fork_rng():
            torch.manual_seed(config["seed"])
            model = getattr(transformers, name+"ForCausalLM")(specification).eval().requires_grad_(False)
        self.kernel = LiveInterventions(model, "fixture-"+digest(config["model"]), fixture=True)
        self.width = specification.hidden_size

    def row(self, row):
        if row.get("split") != "fixture":
            raise Blocked("Fixture driver refuses study rows")
        if "model_revision" in row and row["model_revision"] != self.kernel.revision:
            raise Blocked("Fixture row belongs to a different checkpoint")
        return {**row, "model_revision": self.kernel.revision}

    def pairs(self, key="pairs"):
        pairs = [{**p, "recipient": self.row(p["recipient"]), "donor": self.row(p["donor"])}
                 for p in self.config[key]]
        if not pairs or len({p["id"] for p in pairs}) != len(pairs):
            raise ValueError("Unique fixture pairs are required")
        return pairs

    def site(self):
        return Site(**self.config["site"])

    def artifact(self, name, value):
        self.output.mkdir(parents=True, exist_ok=True)
        path = self.output/name
        if path.exists() and read_json(path) != value:
            raise Blocked("Fixture result changed; use a new output directory")
        write_json(path, value)
        return path


def localize(context):
    from econ_mechanistic.stage1.localization import measure

    layers = len(context.kernel.model.model.layers)
    sites = [Site(f"model.layers.{i}", role) for i in range(layers)
             for role in ("a_final", "a_span", "answer_position")]
    pairs = context.pairs()
    measurements = measure(context.kernel, pairs, sites)
    by_site = defaultdict(list)
    for row in measurements:
        by_site[row["module"], row["role"]].append(row)
    summaries = []
    for (module, role), rows in by_site.items():
        usable = [r for r in rows if r["input_swap_gap"] != r["baseline_gap"]]
        summary = {"module": module, "role": role, "excluded_zero_input_effect": len(rows)-len(usable)}
        if len({r["cluster_id"] for r in usable}) >= 2:
            values = [(r["patched_gap"]-r["baseline_gap"])/(r["input_swap_gap"]-r["baseline_gap"])
                      for r in usable]
            summary.update(interval(values, usable, repetitions=context.repetitions, level=.95,
                                    seed=context.config["seed"], stratify=True))
        summaries.append(summary)
    return {"measurements": measurements, "sites": summaries}


def route(context):
    from econ_mechanistic.stage1.routing import knockout

    layer = context.config["candidate_layer"]
    layers = len(context.kernel.model.model.layers)
    attention = [f"model.layers.{i}.self_attn" for i in range(layer+1, layers)]
    reports = []
    for item in context.config["rows"]:
        row = context.row(item)
        baseline = float(context.kernel.baseline(row)["gap"])
        a = row["sites"]["a"]
        if attention:
            number = float(knockout(context.kernel, row, attention, a["numbers"])["gap"])
            final = float(knockout(context.kernel, row, attention, [a["final"]])["gap"])
        else:
            number = final = baseline
        reports.append({"id": row["id"], "baseline_gap": baseline, "number_knockout_gap": number,
                        "final_knockout_gap": final, "number_knockout_fraction":
                        abs(number-baseline)/abs(baseline) if baseline else None})
    return {"candidate_layer": layer, "attention_modules": attention, "rows": reports}


def probe(context):
    from econ_mechanistic.stage1.probes import fit_probe

    train = [context.row(r) for r in context.config["train"]]
    validation = [context.row(r) for r in context.config["validation"]]
    sites = [context.site(), Site("model.layers.0", context.site().role)]
    item_count = len(train)+len(validation)
    cache_bytes = item_count * context.width * 4 * sum(
        max(len(row["sites"]["a"]["span"]) if site.role == "a_span" else 1
            for row in train+validation) for site in sites)
    print(f"Fixture probe capture estimate: {cache_bytes} bytes", flush=True)
    groups = lambda rows: [r["cluster_id"] for r in rows]
    feature_rows = {
        site.module: (np.stack([context.kernel.capture(r, site).mean(1)[0].numpy() for r in train]),
                      np.stack([context.kernel.capture(r, site).mean(1)[0].numpy() for r in validation]))
        for site in sites
    }
    feature_rows["parsed_numbers"] = ([r["parsed_numbers"] for r in train],
                                      [r["parsed_numbers"] for r in validation])
    result = {}
    for target in context.config["targets"]:
        y, vy = [r["targets"][target] for r in train], [r["targets"][target] for r in validation]
        result[target] = {}
        for name, (x, vx) in feature_rows.items():
            _, report = fit_probe(x, y, groups(train), vx, vy, groups(validation), context.config["probe"])
            result[target][name] = report
        rng = np.random.default_rng(context.config["seed"])
        permutation = rng.permutation(len(y))
        x, vx = feature_rows[context.site().module]
        _, control = fit_probe(x, np.asarray(y)[permutation], groups(train), vx, vy, groups(validation),
                               context.config["probe"])
        result[target]["permuted_control"] = control
    return {"capture_estimate_bytes": cache_bytes, "targets": result, "interpretation": "correlational"}


def train_das(context):
    from shutil import copyfile

    from econ_mechanistic.stage2a.step7 import SerialFits, run_grid, site_pool
    from econ_mechanistic.stage2a.targets import rivals

    branch = context.config["target_branch"]
    expected = set(rivals(branch))
    def adapt(key):
        output = []
        for pair in context.pairs(key):
            declared = pair["target_p_a"]
            if set(declared) != expected:
                raise Blocked("Fixture grid requires every rival on its declared branch")
            output.append({**pair, "primary": True, "template": pair.get("template", "canonical"),
                           "cell": pair.get("cell", 1), "donor_problem_id": pair.get("donor_problem_id", pair["id"]),
                           "targets": {t: {"p_a": probability, "base_p_a": .5, "predicted_change": float(
                               np.log(probability/(1-probability)))} for t, probability in declared.items()}})
        return output

    train, validation = adapt("train_pairs"), adapt("validation_pairs")
    settings = {**context.policy["analysis"]["das"], "epochs": context.config["fixture_epochs"]}
    sites = [Site(**configs) for configs in context.config["sites"]]
    ranks, seeds = context.config["ranks"], context.config["fit_seeds"]
    if len(seeds) != 3 or len(set(seeds)) != 3:
        raise Blocked("DAS comparison requires three distinct seeds")
    pools = {site: site_pool(train, site)[0] for site in sites}
    gates = {**context.gates, "bootstrap": {**context.gates["bootstrap"], "gate_B": context.repetitions}}
    controls = context.config["permutation_seeds"]
    random = context.config.get("random_subspace_seeds", controls)
    runner = SerialFits(context.kernel, context.width, context.output, digest(context.config), settings,
                        context.config["seed"], None, gates)
    result = run_grid(runner, branch, sites, [], pools, validation, seeds, ranks, control_seeds=controls,
                      random_seeds={rank: random for rank in ranks}, support_targets=False)
    if result.get("replay"):
        rotation = context.output/result["replay"]["winner"]["rotation"]
        copyfile(rotation, context.output/"fixture-rotation.pt")
    return result


def measure_once(context):
    from econ_interp.shared.checkpoint import Objects
    from econ_mechanistic.shared.confirmation import ConfirmationLedger

    pairs = context.pairs()
    site = context.site()
    frozen = context.config["frozen_fixture"]
    if frozen["site"] != vars(site) or frozen["pairs_sha256"] != digest(context.config["pairs"]):
        raise Blocked("Fixture procedure differs from its frozen inventory")
    identity = {"run_id": frozen["run_id"], "model": "fixture", "model_revision": context.kernel.revision,
                "freeze_sha256": digest(frozen), "winner_sha256": digest(frozen.get("winner", vars(site))),
                "split_sha256": digest([p["id"] for p in pairs]),
                "procedure_sha256": digest({"site": vars(site), "kind": "full_site_floor"}),
                "human4_sha256": digest({"fixture": True})}
    objects = Objects(str(context.output/"fixture-ledger"))
    ledger = ConfirmationLedger(objects, identity, 1_000_000)
    def measure(phase, instrument=None):
        from econ_mechanistic.stage1.localization import measure as full_swap

        results = []
        for pair in pairs:
            unit = {"purpose": "fixture", "pair": pair["id"], "measurement": phase}
            claim = ledger.acquire(unit)
            filename = "fixture-measurement-"+digest(unit)+".json"
            if claim["reused"]:
                path = context.output/filename
                objects.get(claim["receipts"][0], path)
                result = read_json(path)
            else:
                if instrument is None:
                    result = full_swap(context.kernel, [pair], [site])[0]
                else:
                    recipient, donor = pair["recipient"], pair["donor"]
                    result = {"pair_id": pair["id"], "cluster_id": pair["cluster_id"], "b_type": pair["b_type"],
                              "model_revision": context.kernel.revision,
                              "baseline_gap": float(context.kernel.baseline(recipient)["gap"]),
                              "input_swap_gap": float(context.kernel.baseline(donor)["gap"]),
                              "patched_gap": float(context.kernel.patch(recipient, donor, site,
                                                                        instrument=instrument)["gap"])}
                result.update({key: pair[key] for key in ('cell', 'predicted_change', 'max_payoff_change')
                               if key in pair})
                path = context.artifact(filename, result)
                ref = objects.put(path, ledger.prefix+"/results/"+filename)
                ledger.commit(claim, [ref])
            results.append(result)
        return results

    def ratio(rows):
        from econ_mechanistic.stage2a.scoring import recovery
        return recovery(rows, repetitions=context.repetitions, seed=context.config['seed'],
                        unoriented_fixture=True)['estimate']

    results = measure("full_site_floor")
    recovery = ratio(results)
    limits = context.gates["bottleneck"]["full_site_floor"]
    floor = ("UNRESOLVED" if recovery is None else "PASS" if recovery >= limits["pass_min"]
             else "BYPASS" if recovery < limits["bypass_below"] else "BETWEEN")
    report = {"results": results, "inventory_sha256": digest(frozen), "full_site_ratio": recovery,
              "fixture_full_site_floor": floor}
    winner = frozen.get("winner")
    if floor == "PASS" and winner is not None:
        from pyvene import LowRankRotatedSpaceIntervention

        def rotation(value):
            path = (context.output/value["file"]).resolve()
            if not path.is_relative_to(context.output) or file_hash(path) != value["sha256"]:
                raise Blocked("Frozen fixture rotation differs from the declared artifact")
            instrument = LowRankRotatedSpaceIntervention(embed_dim=context.width, low_rank_dimension=value["rank"])
            instrument.load_state_dict(torch.load(path, weights_only=True))
            return instrument

        # Validate the whole frozen rotation inventory before acquiring a winner unit.
        controls = [rotation(item) for item in frozen["permuted_rotations"]]
        if not controls:
            raise Blocked("Fixture confirmation requires frozen permuted rotations")
        instrument = rotation(winner)
        winner_result = measure("winner", instrument)
        null_ratios = [ratio(measure(f"permuted-{index}", control)) for index, control in enumerate(controls)]
        observed = ratio(winner_result)
        percentile = float(np.quantile(null_ratios, .95)) if all(value is not None for value in null_ratios) else None
        report["fixture_confirmation"] = {
            "winner": winner_result, "input_swap_fraction": observed, "permuted_p95": percentile,
            "decision": "UNRESOLVED" if observed is None or percentile is None else
                        "PASS" if observed > percentile else "FAIL",
        }
    return report

def main(step):
    parser = argparse.ArgumentParser(description=f"Run Step {step} apparatus and report checks.")
    parser.add_argument("--config", type=Path, required=step != 6)
    parser.add_argument("--output", type=Path, required=step != 6)
    if step in {4, 5, 6, 7}:
        parser.add_argument("--pre-freeze", action="store_true",
                            help="Exploratory study route with recorded Step 7 authority" if step == 7 else
                            "Exploratory study run before the cohort freeze (D75)")
    if step == 6:
        parser.add_argument("--upload-service", action="store_true", help="Run one shared uploader for Step 6 jobs")
    if step == 7:
        parser.add_argument("--boundless", action="store_true", help="Run the separate exploratory D52 queue")
        parser.add_argument("--devices", help="Comma-separated visible CUDA devices for fit workers")
        parser.add_argument("--gpu-pool", help="Shared host-local GPU lock directory")
        parser.add_argument("--borrow-devices", help="Additional CUDA devices to lease when idle")
        parser.add_argument("--time-first-fit", action="store_true")
    args = parser.parse_args()
    root = package_root()
    if step == 6 and args.upload_service:
        if args.config or args.output:
            parser.error("--upload-service takes no study config or output")
        from econ_interp.shared.storage_runtime import serve_uploads
        serve_uploads(root)
        return 0
    if args.config is None or args.output is None:
        parser.error("--config and --output are required")
    output = args.output.resolve()
    config = parse_data(args.config.read_bytes())
    if step == 7 and config.get('purpose') == 'study':
        from econ_mechanistic.shared.study_job3 import run

        try:
            result = run(root, config, output, pre_freeze=args.pre_freeze, boundless=args.boundless,
                         devices=args.devices.split(',') if args.devices else None,
                         time_first_fit=args.time_first_fit, gpu_pool=args.gpu_pool,
                         borrow_devices=args.borrow_devices.split(',') if args.borrow_devices else ())
        except (Blocked, OSError, ValueError, KeyError) as exc:
            print(f'BLOCKED: {exc}', file=sys.stderr)
            return 2
        print({'step': 7, **result})
        return 2 if result['decision'] == 'UNRESOLVED' or result['decision'].startswith('BLOCKED') else 0
    if step in {4, 5, 6} and config.get('purpose') == 'study':
        from econ_mechanistic.shared.study_job2 import run
        try:
            result = run(root, config, output, step=step, pre_freeze=args.pre_freeze)
        except (Blocked, OSError, ValueError, KeyError) as exc:
            print(f'BLOCKED: {exc}', file=sys.stderr)
            return 2
        print({'step': step, 'decision': result['decision']})
        return 2 if result['decision'] == 'UNRESOLVED' and not result.get('completed') else 0
    if getattr(args, 'pre_freeze', False):
        parser.error('--pre-freeze needs a study config')
    if step == 7 and (args.boundless or args.devices or args.time_first_fit or args.gpu_pool or args.borrow_devices):
        parser.error('--boundless, --devices and --time-first-fit need a study config')
    context = Fixture(config, output, root)
    from econ_mechanistic.shared import fixture_followup
    operation = {4: localize, 5: route, 6: probe, 7: train_das, 8: measure_once,
                 9: fixture_followup.cells, 10: fixture_followup.necessity, 11: fixture_followup.attribution,
                 12: fixture_followup.path_check, 13: fixture_followup.circuit_validation,
                 14: fixture_followup.replicate, 15: fixture_followup.transfer}[step]
    if step in {4, 5, 6} and 'job2' in config:
        from econ_mechanistic.shared.fixture_job2 import run
        result = run(context, step)
    else:
        result = operation(context)
    context.artifact(f"fixture-step{step:02d}.json", {
        "analysis": "fixture", "scientific_pass": False, "model_revision": context.kernel.revision,
        "backend": context.kernel.backend, "input_sha256": digest(config),
        "result_sha256": digest(result), "result": result,
    })
    return 0
