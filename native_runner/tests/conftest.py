"""triton 随 CUDA 版 PyTorch 安装。缺少它时跳过显卡相关测试。"""

from importlib.util import find_spec

import pytest

HAS_TRITON = find_spec("triton") is not None
collect_ignore = [] if HAS_TRITON else [
    f"test_{name}.py" for name in (
        "fl_gpu_field", "fl_gpu_returns", "fl_skills", "fl_student_batch", "fl_x86_benchmark",
        "replay252k_duel", "replay252k_neural", "replay252k_parallel", "replay252k_tactics", "replay252k_volume",
    )
]


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    report = (yield).get_result()
    error = call.excinfo.value if call.excinfo else None
    if report.failed and not HAS_TRITON and isinstance(error, ModuleNotFoundError) and error.name == "triton":
        report.outcome = "skipped"
        report.longrepr = (str(item.path), item.location[1] or 0, "Skipped: 需要 CUDA 版 PyTorch 附带的 triton")
