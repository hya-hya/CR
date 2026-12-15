package com.firstlight.offline;

import android.app.Service;
import android.content.Intent;
import android.os.Bundle;
import android.os.IBinder;
import android.util.Log;
import java.util.concurrent.TimeUnit;

/** Waydroid 使用宿主架构运行模型。服务无网络权限，只接收同签名进程的显式绑定。 */
public final class LocalPolicyService extends Service {
    private OnDeviceOrtPolicy policy;
    private String loadedId;

    private final ILocalPolicy.Stub endpoint = new ILocalPolicy.Stub() {
        @Override public synchronized long preload(String id, String sha, String schemaSha) {
            OnDeviceOrtPolicy.ModelSpec spec = PolicyModelCatalog.forId(id);
            if (!spec.modelSha256.equals(sha)) throw new IllegalArgumentException("模型摘要不一致");
            OnDeviceOrtPolicy next = new OnDeviceOrtPolicy(LocalPolicyService.this, spec);
            try {
                if (!next.schemaSha256().equals(schemaSha)) throw new IllegalArgumentException("张量契约不一致");
                long elapsed = next.preload().get(60, TimeUnit.SECONDS);
                if (policy != null) policy.close();
                policy = next;
                loadedId = id;
                Log.i("FLOrtService", "ready abi=" + System.getProperty("os.arch") + " model=" + id);
                return elapsed;
            } catch (Exception error) {
                next.close();
                throw new IllegalStateException("推理服务加载失败 " + error);
            }
        }

        @Override public synchronized Bundle infer(String id, String sha, Bundle inputs) {
            if (policy == null || !id.equals(loadedId) || !PolicyModelCatalog.forId(id).modelSha256.equals(sha)) {
                throw new IllegalStateException("模型未加载或已切换");
            }
            if (inputs.size() != OnDeviceOrtPolicy.INPUT_COUNT) throw new IllegalArgumentException("张量数量异常");
            byte[][] tensors = new byte[OnDeviceOrtPolicy.INPUT_COUNT][];
            for (int i = 0; i < tensors.length; i++) tensors[i] = inputs.getByteArray(Integer.toString(i));
            try {
                OnDeviceOrtPolicy.StepResult step = policy.submitStep(tensors).get(20, TimeUnit.SECONDS);
                Bundle result = new Bundle();
                result.putLong("gate", step.gate);
                result.putLong("count", step.microActionCount);
                result.putLongArray("index", step.candidateIndex);
                result.putLongArray("uid", step.candidateUid);
                result.putLongArray("target", step.targetCell);
                result.putLongArray("delay", step.delayOffsetBin);
                result.putFloatArray("hidden", step.nextHidden);
                result.putFloatArray("cell", step.nextCell);
                result.putLong("loadNs", step.modelLoadNanos);
                result.putLong("forwardNs", step.forwardNanos);
                return result;
            } catch (Exception error) {
                throw new IllegalStateException("推理失败 " + error);
            }
        }
    };

    @Override public IBinder onBind(Intent intent) { return endpoint; }

    @Override public void onDestroy() {
        synchronized (endpoint) {
            if (policy != null) policy.close();
            policy = null;
        }
        super.onDestroy();
    }
}
