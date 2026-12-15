package com.firstlight.localruntime;

import android.app.Activity;
import android.content.Intent;
import android.os.Bundle;
import android.os.Build;
import java.util.Arrays;
import com.firstlight.offline.WaydroidPolicy;
import android.util.Log;
import android.view.Gravity;
import android.view.View;
import android.widget.Button;
import android.widget.LinearLayout;
import android.widget.TextView;

import com.chaquo.python.Python;
import com.chaquo.python.android.AndroidPlatform;
import com.firstlight.offline.OnDeviceOrtPolicy;
import com.firstlight.offline.PolicyModelCatalog;
import com.firstlight.offline.RuntimeUpdateInstaller;

import java.util.concurrent.TimeUnit;

/** 先检查资源和端上推理，带引擎时允许显式启动原始客户端。 */
public final class CompatActivity extends Activity {
    private static final String TAG = "FLRuntimeCheck";
    private TextView status;
    private Button launch;
    private boolean checkEngine;
    private String checkId;

    private void report(String message) {
        Log.i(TAG, message);
        runOnUiThread(() -> status.setText(getTitle() + "\n\n" + message
                + "\n\n未接入离线大厅和对战，当前仅做启动检查。"));
    }

    private void launchClient() {
        if (!checkEngine || isFinishing() || isDestroyed()) return;
        Intent intent = new Intent().setClassName(this, CheckApplication.CLIENT);
        intent.putExtra("check_id", checkId);
        startActivity(intent);
    }

    @Override public void onCreate(Bundle state) {
        super.onCreate(state);
        checkId = getIntent().getStringExtra("check_id");
        if (checkId == null || !checkId.matches("[a-f0-9]{32}")) checkId = "manual";
        Log.i(TAG, "runtime_begin id=" + checkId);
        checkEngine = "com.firstlight.enginecheck".equals(getPackageName());
        status = new TextView(this);
        status.setTextSize(18);
        status.setPadding(48, 48, 48, 48);
        status.setGravity(Gravity.CENTER);
        LinearLayout content = new LinearLayout(this);
        content.setOrientation(LinearLayout.VERTICAL);
        content.setGravity(Gravity.CENTER);
        content.addView(status);
        launch = new Button(this);
        launch.setText("启动 16.635.1 原始客户端");
        launch.setOnClickListener(view -> launchClient());
        launch.setVisibility(View.GONE);
        content.addView(launch);
        setContentView(content);
        new Thread(this::check, "fl-compat").start();
    }

    private void check() {
        try {
            report("正在校验内置资源");
            String installed = RuntimeUpdateInstaller.ensureInstalled(this, null);
            String reused = RuntimeUpdateInstaller.ensureInstalled(this, null);
            if (!"reused".equals(reused)) throw new IllegalStateException("无法复用已安装的资源");
            report("资源首次检查 " + installed + "，复查 " + reused);
            if (checkEngine) {
                // 仅通过 Android 标准加载接口验证原始库，不调用任何私有入口。
                report("正在检查 ARM64 原生库");
                System.loadLibrary("fmod");
                System.loadLibrary("scid_sdk");
                System.loadLibrary("g");
                Log.i(TAG, "engine_loaded abi=" + System.getProperty("os.arch"));
            }
            report("正在加载观测模块");
            if (!Python.isStarted()) Python.start(new AndroidPlatform(getApplicationContext()));
            Log.i(TAG, "python_started");
            Python python = Python.getInstance();
            python.getModule("os").get("environ").callAttr("__setitem__", "OPENBLAS_NUM_THREADS", "1");
            String ruleset = python.getModule("fl_royale.runtime_profile").get("RULESET_ID").toString();
            if (!"ready".equals(python.getModule("mobile_fair").callAttr("prewarm").toString())) {
                throw new IllegalStateException("观测模块预热失败");
            }
            String model = PolicyModelCatalog.DEFAULT_ID;
            report("正在测试模型 " + model);
            // 使用同一份自训模型的张量基准，不作为游戏观测或对局记录。
            boolean split = checkEngine && (Arrays.asList(Build.SUPPORTED_64_BIT_ABIS).contains("x86_64")
                    || getIntent().getBooleanExtra("waydroid", false));
            Log.i(TAG, "ort_backend=" + (split ? "binder" : "local"));
            try (OnDeviceOrtPolicy policy = new OnDeviceOrtPolicy(this, PolicyModelCatalog.forId(model),
                    split ? new WaydroidPolicy(this, model) : null)) {
                policy.preload().get(90, TimeUnit.SECONDS);
                Log.i(TAG, PolicyParity.verify(getAssets(), policy));
            }
            Log.i(TAG, "runtime_ok id=" + checkId + " ruleset=" + ruleset + " model=" + model + " first=" + installed
                    + " second=" + reused + " abi=" + System.getProperty("os.arch"));
            report((checkEngine ? "ARM64 引擎加载通过\n" : "") + "资源安装与复用通过\n"
                    + model + " 与 PyTorch 六步比对通过");
            if (checkEngine) runOnUiThread(() -> {
                launch.setVisibility(View.VISIBLE);
                if (getIntent().getBooleanExtra("start_client", false)) launchClient();
            });
        } catch (Exception | LinkageError failure) {
            Log.e(TAG, "runtime_failed id=" + checkId, failure);
            report("检查失败\n" + failure);
        }
    }
}
