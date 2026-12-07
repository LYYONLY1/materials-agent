import argparse
import json
import sys
from contextlib import nullcontext
from pathlib import Path

import httpx

from .client import MaterialsClient


def parser():
    root = argparse.ArgumentParser(description="Control a running Materials Agent")
    root.add_argument("--url", default="http://127.0.0.1:8000")
    actions = root.add_subparsers(dest="action", required=True)
    for name in ("plan", "start"):
        action = actions.add_parser(name)
        action.add_argument("message")
        action.add_argument("--backend", choices=("mock", "ase"), default="mock")
        action.add_argument("--conversation-id")
        action.add_argument("--source-task-id")
        if name == "start":
            action.add_argument("--key")
    for name in ("run", "task", "wait", "export", "structure"):
        action = actions.add_parser(name)
        action.add_argument("id")
        if name == "export":
            action.add_argument("--format", choices=("md", "html", "csv", "bib"), default="md")
        if name == "structure":
            action.add_argument("--stage", choices=("initial", "final"), default="final")
            action.add_argument("--step", type=int)
        if name == "wait":
            action.add_argument("--timeout", type=float, default=60)
    resume = actions.add_parser("resume")
    resume.add_argument("id")
    resume.add_argument("fields", type=json.loads, help='JSON object, such as {"approved":true}')
    fab = actions.add_parser("fab-alarm", help="Query simulated Fab alarm records offline")
    fab.add_argument("dataset", type=Path)
    fab.add_argument("alarm")
    fab.add_argument("--shift", required=True)
    fab.add_argument("--device", help="Exact equipment ID; required when an alarm matches multiple devices")
    screen = actions.add_parser("screen", help="Screen isotropic strain candidates from a completed experiment")
    screen.add_argument("id")
    screen.add_argument("--strains", required=True, nargs="+", type=float)
    screen.add_argument("--review-budget", type=int, required=True)
    screen.add_argument("--potential", choices=("mace", "morse"), default="mace")
    screen.add_argument("--approved", action="store_true")
    screen.add_argument("--batch-dir", type=Path, help="Save progress and resume when rerun with the same inputs")
    report = actions.add_parser("screen-report", help="Export a saved screening report offline")
    report.add_argument("report", type=Path)
    report.add_argument("--format", choices=("csv", "html"), default="csv")
    report.add_argument("--output", type=Path)
    benchmark = actions.add_parser("screen-benchmark", help="Compare adaptive and random selection on a fixed dataset")
    benchmark.add_argument("cases", type=Path)
    benchmark.add_argument("--review-budget", type=int, required=True)
    benchmark.add_argument("--trials", type=int, default=100)
    benchmark.add_argument("--atom-count", type=int, help="Atoms per candidate for the meV/atom comparison")
    for name in ("tb-bands", "tb-ohc"):
        postprocess = actions.add_parser(name, help="Postprocess DeePTB real-space Hamiltonian blocks")
        postprocess.add_argument("basis", type=Path)
        postprocess.add_argument("hamiltonian", type=Path)
        if name == "tb-bands":
            postprocess.add_argument("kpoints", type=Path)
            postprocess.add_argument("--overlap", type=Path)
            postprocess.add_argument("--reference", type=Path)
        else:
            postprocess.add_argument("operator", type=Path)
            postprocess.add_argument("--fermi-ev", type=float, required=True)
            postprocess.add_argument("--eta-ev", type=float, required=True)
            postprocess.add_argument("--grid", action="append", type=int, nargs=3, required=True)
            postprocess.add_argument("--axes", default="xy")
    return root


def execute(args, client: MaterialsClient | None):
    if args.action == "fab-alarm":
        from .fab_alarms import query_alarm

        dataset = json.loads(args.dataset.read_text(encoding="utf-8-sig"))
        return query_alarm(dataset, args.alarm, args.shift, args.device)
    if args.action == "screen-report":
        from .screening import screening_report

        content = screening_report(json.loads(args.report.read_text(encoding="utf-8-sig")), format=args.format)
        if args.output is None:
            return content
        if args.output.resolve() == args.report.resolve():
            raise ValueError("Choose an output path different from the input report")
        args.output.write_text(content, encoding="utf-8", newline="")
        return str(args.output)
    if args.action in {"tb-bands", "tb-ohc"}:
        from .tight_binding import TightBinding, numeric_array

        if args.action == "tb-bands":
            model = TightBinding.read(args.basis, args.hamiltonian, args.overlap)
            return model.bands(numeric_array(args.kpoints), numeric_array(args.reference) if args.reference else None)
        model = TightBinding.read(args.basis, args.hamiltonian)
        return model.orbital_hall(numeric_array(args.operator), args.fermi_ev, args.eta_ev, args.grid, args.axes)
    if args.action in {"screen", "screen-benchmark"}:
        from .screening import benchmark_selection, screen

        if args.action == "screen":
            return screen(client, args.id, args.strains, args.review_budget, args.potential,
                          approved=args.approved, batch_dir=args.batch_dir)
        return benchmark_selection(json.loads(args.cases.read_text(encoding="utf-8")), args.review_budget,
                                   args.trials, atom_count=args.atom_count)
    if args.action in {"plan", "start"}:
        options = {"backend": args.backend, "conversation_id": args.conversation_id, "source_task_id": args.source_task_id}
        return client.plan(args.message, **options) if args.action == "plan" else client.start(args.message, key=args.key, **options)
    if args.action == "resume":
        if not isinstance(args.fields, dict):
            raise ValueError("Resume fields must be a JSON object")
        return client.resume(args.id, **args.fields)
    if args.action == "wait":
        return client.wait(args.id, timeout=args.timeout)
    if args.action == "export":
        return client.report(args.id, args.format)
    if args.action == "structure":
        return client.structure(args.id, stage=args.stage, step=args.step)
    return client.run(args.id) if args.action == "run" else client.task(args.id)


def main():
    args = parser().parse_args()
    with (nullcontext() if args.action in {"screen-report", "fab-alarm"} else MaterialsClient(args.url)) as client:
        try:
            output = execute(args, client)
        except (httpx.HTTPError, OSError, ValueError, RuntimeError) as error:
            print(error, file=sys.stderr)
            return 1
    print(output if isinstance(output, str) else json.dumps(output, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
