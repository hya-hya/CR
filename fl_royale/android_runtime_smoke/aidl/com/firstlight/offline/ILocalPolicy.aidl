package com.firstlight.offline;
import android.os.Bundle;

// 仅传输模型校验信息和单次推理张量，循环状态仍由客户端管理。
interface ILocalPolicy {
    long preload(String id, String modelSha256, String schemaSha256);
    Bundle infer(String id, String modelSha256, in Bundle inputs);
}
