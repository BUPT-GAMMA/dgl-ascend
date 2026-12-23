bash /home/zqm/dgl-ascend/script/build_dgl_ascend.sh
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export DGL_LIBRARY_PATH="${PWD}/build"
python /home/zqm/dgl-ascend/tests/ascend/test_sddmm_coo_hetero_performance_npu.py
python /home/zqm/dgl-ascend/tests/ascend/test_sddmm_coo_performance_npu.py
python /home/zqm/dgl-ascend/tests/ascend/test_sddmm_csr_hetero_performance_npu.py
python /home/zqm/dgl-ascend/tests/ascend/test_sddmm_csr_performance_npu.py

python /home/zqm/dgl-ascend/tests/ascend/test_sddmm_coo_accuracy_npu.py
python /home/zqm/dgl-ascend/tests/ascend/test_sddmm_coo_hetero_accuracy_npu.py
python /home/zqm/dgl-ascend/tests/ascend/test_sddmm_csr_accuracy_npu.py
python /home/zqm/dgl-ascend/tests/ascend/test_sddmm_csr_hetero_accuracy_npu.py
