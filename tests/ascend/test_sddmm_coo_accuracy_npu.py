"""Full SDDMMCoo MARE/MERE/RMSE report; see the CSR accuracy runner docstring.

    PYTHONPATH=python:$PYTHONPATH DGL_LIBRARY_PATH=$PWD/build python3 \
        tests/ascend/test_sddmm_coo_accuracy_npu.py --device 4
"""

from test_sddmm_csr_accuracy_npu import Case, run_accuracy


CASES = (
    Case("eu", (128, 96, 511), (32,)),
    Case("ee", (1024, 1024, 8192), (64,)),
    Case("ev", (4096, 2048, 65536), (64,)),
    Case("vu", (10000, 5000, 200000), (128,)),
    Case("vv", (100000, 100000, 2000000), (64,)),
    Case("uv", (4096, 4096, 65536), (8, 32)),
    Case("uv", (50000, 50000, 800000), (8, 16)),
    Case("uv", (10000, 20000, 200000), (128,)),
    Case("uv", (100000, 100000, 1000000), (64,)),
    Case("uv", (8192, 8192, 65536), (128,)),
    Case("ue", (10000, 10000, 500000), (64,)),
    Case("uv", (50000, 5000, 500000), (8, 16)),
    Case("uv", (200000, 200000, 1000000), (64,)),
    Case("uv", (8192, 8192, 131072), (4, 64)),
    Case("uv", (4096, 4096, 65536), (8, 32)),
    Case("uv", (50000, 50000, 1000000), (4, 32)),
    Case("uv", (10000, 50000, 300000), (128,)),
    Case("uv", (20000, 20000, 250000), (96,)),
)


if __name__ == "__main__":
    run_accuracy("SDDMMCoo", "coo", CASES)
