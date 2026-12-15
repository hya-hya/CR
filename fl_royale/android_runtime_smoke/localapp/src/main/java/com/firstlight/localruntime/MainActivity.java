package com.firstlight.localruntime;

import android.app.Activity;
import android.os.Bundle;

/** 仅作为编译端上 Chaquopy + ONNX Runtime 运行时组件的容器入口，不注入最终原版游戏 APK。 */
public final class MainActivity extends Activity {
    @Override
    protected void onCreate(Bundle state) {
        super.onCreate(state);
        finish();
    }
}
