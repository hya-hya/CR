#pragma once

namespace firstlight {

// 声明槽位类型的 FlexSlot 不是卡牌形态，不能原样写入对局配置。
constexpr int equipped_local_form(int slot, int availability, int stored_form) {
  const int allowed = slot == 0 ? 1 : slot == 1 ? 2 : slot == 2 ? 3 : 0;
  const int supported = availability & allowed;
  if (stored_form == 1 || stored_form == 2) {
    return (supported & stored_form) ? stored_form : 0;
  }
  // 原生灵活槽未保存具体形态时，和大厅的默认选择一致：优先觉醒。
  if (slot == 2 && stored_form == 5) {
    return (supported & 1) ? 1 : (supported & 2) ? 2 : 0;
  }
  return 0;
}

}  // namespace firstlight
