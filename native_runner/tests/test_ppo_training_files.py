"""仅使用临时普通文件，验证本地训练连接的文件变更监视。"""

from pathlib import Path
import shutil
import subprocess
import sys

import pytest


@pytest.mark.skipif(sys.platform != "linux" or not shutil.which("g++"), reason="需要 Linux inotify 和 g++")
def test_training_files_detect_rewrite_and_replacement(tmp_path):
    include = Path(__file__).resolve().parents[2] / "fl_royale/baseline/native_runner/probe"
    program = tmp_path / "watch"
    subprocess.run(
        ["g++", "-std=c++17", "-Wall", "-Werror", "-I", str(include), "-x", "c++", "-", "-o", str(program)],
        check=True, text=True, input=r"""
#include <sys/inotify.h>
#include <sys/stat.h>
#include <unistd.h>
#include <cassert>
#include <cerrno>
#include <fstream>
#include <string>
#include "ppo_files_v16.h"

int main() {
  const char *paths[] = {"a", "b", "c", "d"};
  for (int i = 0; i < 4; ++i) {
    for (auto path : paths) std::ofstream(path) << "1";
    TrainingFiles files;
    assert(files.bind(paths));
    assert(files.unchanged());
    assert(std::ifstream(paths[i]).get() == '1');
    assert(files.unchanged());
    switch (i) {
      case 0: std::ofstream(paths[i]) << "2"; std::ofstream(paths[i]) << "1"; break;
      case 1: std::ofstream("tmp") << "1"; assert(rename("tmp", paths[i]) == 0); break;
      case 2: assert(unlink(paths[i]) == 0); break;
      case 3: { std::ofstream stream(paths[i], std::ios::app); break; }
    }
    assert(!files.unchanged());
    assert(!files.unchanged());
    assert(!files.bind(paths));
  }
}
""")
    subprocess.run([program], cwd=tmp_path, check=True)
