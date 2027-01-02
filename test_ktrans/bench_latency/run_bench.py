"""Single-configuration offline latency benchmark entry point for KTransformers."""
from __future__ import annotations

from contextlib import contextmanager, redirect_stderr, redirect_stdout
import json
import os
from pathlib import Path
import sys
import traceback

from latency_bench.config import case_parser, make_config


@contextmanager
def _logs(path: Path):
    sys.stdout.flush()
    sys.stderr.flush()
    saved = (os.dup(1), os.dup(2))
    try:
        with path.open("a", encoding="utf-8", buffering=1) as stream:
            os.dup2(stream.fileno(), 1)
            os.dup2(stream.fileno(), 2)
            with redirect_stdout(stream), redirect_stderr(stream):
                yield
    finally:
        for descriptor, original in zip((1, 2), saved):
            os.dup2(original, descriptor)
            os.close(original)


def main(argv=None) -> int:
    config = make_config(case_parser().parse_args(argv), Path(__file__).resolve().parent)
    from latency_bench.artifacts import RunArtifacts
    from latency_bench.machine import collect_machine

    machine = collect_machine(config.device)
    artifacts = RunArtifacts(config.to_dict(), machine)
    with _logs(artifacts.log_path):
        status, exit_code = "failed", 1
        try:
            try:
                from latency_evaluator import LatencyEvaluator
            except ImportError as exc:
                raise RuntimeError(
                    "Install latency_evaluator in the configured Python environment first"
                ) from exc
            evaluator = LatencyEvaluator(
                config.data_dir,
                config.input_length,
                config.num_samples,
                config.batch_size,
                start_index=config.start_index,
            )
            artifacts.update_config({"batching": evaluator.dataset.batching})
            from latency_bench.methods.ktrans import run

            run(config, evaluator, artifacts)
            from latency_bench.results import build_run_result

            artifacts.flush_requests()
            with (artifacts.case_dir / "requests.jsonl").open(encoding="utf-8") as stream:
                result = build_run_result(artifacts.config, (json.loads(line) for line in stream))
            artifacts.write_result(result)
            artifacts.complete()
            status, exit_code = "completed", 0
        except BaseException as exc:
            artifacts.fail(exc)
            traceback.print_exc()
            if isinstance(exc, KeyboardInterrupt):
                exit_code = 130
            for error in artifacts.failure_write_errors:
                print(error, file=sys.stderr)
        finally:
            print(
                json.dumps(
                    {
                        "run_dir": str(artifacts.root.relative_to(config.output_root)),
                        "status": status,
                    }
                ),
                flush=True,
            )
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
