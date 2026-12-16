# 实验脚本

每个 LR-ASD 实验必须使用独立的 `experiments/<experiment-name>/` 目录，并提供 `README.md`，记录输入、模型、命令、参数和外部结果位置。

使用 NumPy、PyTorch 或 BLAS 的脚本必须在实际执行进程中显式设置 `OPENBLAS_NUM_THREADS=1`、`OMP_NUM_THREADS=1`、`MKL_NUM_THREADS=1` 和 `NUMEXPR_NUM_THREADS=1`。
