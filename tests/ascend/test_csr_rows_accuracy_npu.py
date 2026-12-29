"""Check the four CSR row operators on CPU and NPU against SciPy.

Run with the PyTorch backend and a built DGL sparse extension. Select the
physical device before starting Python. --device is the visible logical ID.

    PYTHONPATH=python:$PYTHONPATH DGL_LIBRARY_PATH=$PWD/build python3 \
        tests/ascend/test_csr_rows_accuracy_npu.py --device 0 --repeat 10

Each round checks all 61 cases in section 3.1.2 for int32 and int64.
Testing both degree directions gives 150 checks per round.
"""

import argparse
import csv
from datetime import datetime
from pathlib import Path

import numpy as np

from csr_rows_cases import NNZ, QUERIES, SLICES, RowTest, select_device


def run_accuracy(device_id, repeat, output_dir):
    device = select_device(device_id)
    import torch

    cpu = torch.device("cpu")
    output_dir.mkdir(parents=True, exist_ok=True)
    checks = failures = 0
    with (output_dir / "accuracy.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ["operator", "case", "idtype", "api", "round", "status", "error"]
        )
        for case in QUERIES + SLICES:
            for dtype in (np.int32, np.int64):
                test = RowTest(case, dtype)
                for incoming in ((False, True) if case.op == NNZ else (False,)):
                    key = (
                        case.op,
                        case.name,
                        dtype.__name__,
                        test.api(incoming),
                    )
                    stage = "CPU"
                    try:
                        test.check(test.prepare(cpu, incoming)(), cpu)
                        stage = "NPU setup"
                        call = test.prepare(device, incoming)
                        for step in range(1, repeat + 1):
                            stage = f"NPU round {step}"
                            test.check(call(), device)
                            writer.writerow([*key, step, "ok", ""])
                            checks += 1
                    except Exception as exc:
                        failures += 1
                        message = f"{stage}: {type(exc).__name__}: {exc}"
                        writer.writerow([*key, "", "error", message])
                        print(*key, message, flush=True)
                    stream.flush()
    print(
        f"Passed {checks} checks, {failures} failures. Reports in {output_dir}"
    )
    if failures or checks != 150 * repeat:
        raise AssertionError(
            "CSR row accuracy checks failed or were incomplete"
        )


def test_csr_rows_accuracy(tmp_path):
    """Allow the suite to be collected by pytest on Ascend test hosts."""
    import pytest

    pytest.importorskip("torch_npu")
    run_accuracy(0, 1, tmp_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--device", type=int, default=0, help="Logical NPU index"
    )
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("build/csr_rows_reports")
        / datetime.now().strftime("%Y%m%d_%H%M%S_%f"),
    )
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    run_accuracy(args.device, args.repeat, args.output_dir)
