#pragma once

// 一个本地连接独占一组监视器。只复用同一组文件的摘要，首次和显式复查仍通读文件。
// 任何写入、替换、卸载、监视丢失、队列溢出或核验错误都会使本次会话永久失效。
class TrainingFiles {
 public:
  TrainingFiles() = default;
  TrainingFiles(const TrainingFiles &) = delete;
  TrainingFiles &operator=(const TrainingFiles &) = delete;
  ~TrainingFiles() {
    if (watch_ >= 0) close(watch_);
  }

  bool bind(const char *const (&paths)[4]) {
    if (watch_ >= 0 || failed_) return false;
    watch_ = inotify_init1(IN_CLOEXEC | IN_NONBLOCK);
    if (watch_ < 0) return false;
    for (int i = 0; i < 4; ++i) {
      paths_[i] = paths[i];
      if (stat(paths[i], &files_[i]) != 0 || !S_ISREG(files_[i].st_mode) ||
          inotify_add_watch(watch_, paths[i], IN_MODIFY | IN_ATTRIB | IN_CLOSE_WRITE | IN_MOVE_SELF |
                                                IN_DELETE_SELF) < 0) {
        close(watch_);
        watch_ = -1;
        return false;
      }
    }
    return true;
  }

  bool unchanged() {
    if (watch_ < 0 || failed_) return false;
    for (int i = 0; i < 4; ++i) {
      struct stat now {};
      const auto &was = files_[i];
      if (stat(paths_[i].c_str(), &now) != 0 || now.st_dev != was.st_dev || now.st_ino != was.st_ino ||
          now.st_size != was.st_size || now.st_ctim.tv_sec != was.st_ctim.tv_sec ||
          now.st_ctim.tv_nsec != was.st_ctim.tv_nsec || now.st_mtim.tv_sec != was.st_mtim.tv_sec ||
          now.st_mtim.tv_nsec != was.st_mtim.tv_nsec) {
        failed_ = true;
        return false;
      }
    }
    alignas(inotify_event) char event[4096];
    ssize_t count;
    do {
      count = read(watch_, event, sizeof(event));
    } while (count < 0 && errno == EINTR);
    failed_ = count >= 0 || errno != EAGAIN;
    return !failed_;
  }

 private:
  int watch_ = -1;
  bool failed_ = false;
  std::string paths_[4];
  struct stat files_[4] {};
};
