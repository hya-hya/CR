package com.firstlight.offline;

import android.content.ComponentName;
import android.content.Context;
import android.content.Intent;
import android.content.ServiceConnection;
import android.content.pm.PackageManager;
import android.os.Build;
import android.os.Bundle;
import android.os.IBinder;
import java.util.Arrays;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;

/** 按模型和张量契约绑定同签名服务。断连立即失败，不混用另一模型或重放旧动作。 */
public final class WaydroidPolicy implements OnDeviceOrtPolicy.Backend, ServiceConnection {
    private static final String PACKAGE = "com.firstlight.ortservice";
    private final Context context;
    private final String modelId;
    private final CountDownLatch connected = new CountDownLatch(1);
    private volatile ILocalPolicy service;
    private boolean bound;

    public WaydroidPolicy(Context context, String modelId) {
        this.context = context.getApplicationContext();
        this.modelId = modelId;
    }

    /** 在 x86_64 转译环境（如 Waydroid）中走同签名本机推理服务，真实 ARM64 设备直跑进程内 ORT。 */
    public static boolean shouldUseBinder(Context context) {
        return Arrays.asList(Build.SUPPORTED_64_BIT_ABIS).contains("x86_64");
    }

    @Override public long preload(String sha, String schemaSha) throws Exception {
        if (context.getPackageManager().checkSignatures(context.getPackageName(), PACKAGE)
                != PackageManager.SIGNATURE_MATCH) {
            throw new IllegalStateException("未安装同签名的 FL Royale 本机推理服务");
        }
        Intent intent = new Intent().setClassName(PACKAGE, "com.firstlight.offline.LocalPolicyService");
        bound = context.bindService(intent, this, Context.BIND_AUTO_CREATE);
        if (!bound || !connected.await(15, TimeUnit.SECONDS) || service == null) {
            throw new IllegalStateException("无法连接本机推理服务");
        }
        return service.preload(modelId, sha, schemaSha);
    }

    @Override public OnDeviceOrtPolicy.StepResult infer(String sha, byte[][] inputs) throws Exception {
        ILocalPolicy current = service;
        if (current == null) throw new IllegalStateException("本机推理服务已断开");
        Bundle wire = new Bundle();
        for (int i = 0; i < inputs.length; i++) wire.putByteArray(Integer.toString(i), inputs[i]);
        Bundle out = current.infer(modelId, sha, wire);
        if (out == null || out.size() != 10) throw new IllegalStateException("推理输出缺失");
        return new OnDeviceOrtPolicy.StepResult(out.getLong("gate"), out.getLong("count"),
                out.getLongArray("index"), out.getLongArray("uid"), out.getLongArray("target"),
                out.getLongArray("delay"), out.getFloatArray("hidden"), out.getFloatArray("cell"),
                out.getLong("loadNs"), out.getLong("forwardNs"));
    }

    @Override public void onServiceConnected(ComponentName name, IBinder binder) {
        service = ILocalPolicy.Stub.asInterface(binder);
        connected.countDown();
    }
    @Override public void onServiceDisconnected(ComponentName name) { service = null; }

    @Override public void close() {
        if (bound) context.unbindService(this);
        bound = false;
        service = null;
    }
}
