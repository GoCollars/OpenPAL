import argparse
import json
from pathlib import Path

from yaml import YAMLError

from .croissant import export_croissant
from .package import Package
from .presets import TASKS
from .union import merge, validate_union


def main(argv=None):
    parser = argparse.ArgumentParser(prog="openpal")
    cmd = parser.add_subparsers(dest="action", required=True)
    cmd.add_parser("tasks", help="list built-in tasks and their matching split rosters")
    cmd.add_parser("adapters", help="list installed openpal-etl adapters")
    create = cmd.add_parser("build", help="convert a raw directory with openpal-etl")
    create.add_argument("adapter", help="source name from 'openpal adapters'")
    create.add_argument("--raw", required=True, help="directory containing the source files")
    create.add_argument("--out", required=True, help="new package directory, must not exist")
    create.add_argument("--splits", help="dogmove, catmeows or a JSON roster path")
    cmd.add_parser("info").add_argument("package")
    check = cmd.add_parser("validate")
    check.add_argument("package")
    check.add_argument("--task", help="built-in name from openpal tasks or a YAML file")
    check.add_argument("--strict", action="store_true")
    union = cmd.add_parser("merge")
    union.add_argument("packages", nargs="+")
    union.add_argument("--out", required=True)
    croissant = cmd.add_parser(
        "export-croissant", help="export MLCommons Croissant 1.0 JSON-LD metadata"
    )
    croissant.add_argument("package")
    croissant.add_argument("--out", help="write Croissant JSON-LD to file instead of stdout")
    args = parser.parse_args(argv)
    try:
        if args.action == "tasks":
            report = TASKS
        elif args.action in ("adapters", "build"):
            try:
                from openpal_etl import ADAPTERS, build
            except ModuleNotFoundError as exc:
                if exc.name != "openpal_etl":
                    raise
                parser.error("Install openpal-etl or openpal to use this command")

            if args.action == "adapters":
                report = sorted(ADAPTERS)
            elif args.adapter not in ADAPTERS:
                parser.error("Available adapters: " + ", ".join(sorted(ADAPTERS)))
            else:
                report = build(args.adapter, args.raw, args.out, split_file=args.splits).info()
        elif args.action == "merge":
            report = merge(args.packages, args.out)
        elif args.action == "info":
            report = Package(args.package).info()
        elif args.action == "export-croissant":
            report = export_croissant(args.package, args.out)
            if args.out is not None:
                return 0
        else:
            if args.strict and not args.task:
                parser.error("--strict requires --task")
            if Path(args.package).is_file():
                _, report = validate_union(args.package, args.task)
            else:
                report = Package(args.package).validate(args.task)
    except (YAMLError, OSError, ValueError, KeyError, ImportError, TypeError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return int(args.action == "validate" and args.strict and report["task"] != "PASS")
