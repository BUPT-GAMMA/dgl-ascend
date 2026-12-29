#!/usr/bin/env bash

test_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)" || exit 1
repo_root="$(dirname "$(dirname "$test_dir")")"
bash "$repo_root/script/build_dgl_ascend.sh"
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export DGL_LIBRARY_PATH="$repo_root/build"

for test_file in \
    test_sddmm_coo_hetero_performance_npu.py \
    test_sddmm_coo_performance_npu.py \
    test_sddmm_csr_hetero_performance_npu.py \
    test_sddmm_csr_performance_npu.py 
    # test_sddmm_coo_accuracy_npu.py \
    # test_sddmm_coo_hetero_accuracy_npu.py \
    # test_sddmm_csr_accuracy_npu.py \
    # test_sddmm_csr_hetero_accuracy_npu.py
do
    echo "正在测试：$test_file"
    python "$test_dir/$test_file"
done
