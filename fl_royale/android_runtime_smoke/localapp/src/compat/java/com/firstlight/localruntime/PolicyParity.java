package com.firstlight.localruntime;

import android.content.res.AssetManager;
import com.firstlight.offline.OnDeviceOrtPolicy;
import org.json.JSONArray;
import org.json.JSONObject;
import java.io.BufferedInputStream;
import java.io.DataInputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.concurrent.TimeUnit;

/** 对照同一权重在桌面 PyTorch 上的输出。每步回灌设备自身的循环状态。 */
final class PolicyParity {
    private PolicyParity() {}

    private static void readInput(DataInputStream in, byte[] target, int index) throws Exception {
        if (in.readInt() != target.length) throw new IllegalStateException("输入长度异常 " + index);
        in.readFully(target);
    }

    static String verify(AssetManager assets, OnDeviceOrtPolicy policy) throws Exception {
        JSONArray specs = new JSONObject(policy.schemaJson()).getJSONArray("inputs");
        final int count = OnDeviceOrtPolicy.INPUT_COUNT;
        byte[][] inputs = new byte[count][];
        try (DataInputStream in = new DataInputStream(new BufferedInputStream(
                assets.open("firstlight/parity.bin")))) {
            if (in.readInt() != 0x464c5031 || in.readInt() != count || specs.length() != count) {
                throw new IllegalStateException("自检数据与张量契约不匹配");
            }
            int steps = in.readInt();
            if (steps != 6) throw new IllegalStateException("自检步数异常");
            for (int i = 0; i < count; ++i) {
                inputs[i] = new byte[specs.getJSONObject(i).getInt("bytes")];
                if (i < count - 2) readInput(in, inputs[i], i);
            }
            long actions = 0;
            float maxDiff = 0;
            for (int step = 0; step < steps; step++) {
                for (int i = count - 2; i < count; ++i) readInput(in, inputs[i], i);
                OnDeviceOrtPolicy.StepResult out = policy.submitStep(inputs).get(30, TimeUnit.SECONDS);
                long[][] discrete = {{out.gate}, {out.microActionCount}, out.candidateIndex,
                        out.candidateUid, out.targetCell, out.delayOffsetBin};
                for (int i = 0; i < discrete.length; ++i) {
                    if (discrete[i] == null || in.readInt() != discrete[i].length) {
                        throw new IllegalStateException("动作张量长度错误 " + i);
                    }
                    for (long value : discrete[i]) {
                        if (in.readLong() != value) {
                            throw new IllegalStateException("动作与 PyTorch 不一致，步 " + step + " 输出 " + i);
                        }
                    }
                }
                actions += out.microActionCount;
                float[][] states = {out.nextHidden, out.nextCell};
                for (int k = 0; k < states.length; k++) {
                    float[] state = states[k];
                    ByteBuffer feedback = ByteBuffer.wrap(inputs[count - 4 + k]).order(ByteOrder.LITTLE_ENDIAN);
                    if (state == null || state.length != policy.stateWidth()
                            || state.length != in.readInt() || feedback.remaining() != state.length * 4) {
                        throw new IllegalStateException("循环状态宽度不符");
                    }
                    for (float value : state) {
                        float expected = in.readFloat();
                        float diff = Math.abs(value - expected);
                        if (!Float.isFinite(diff) || diff > 1e-5 + 1e-5 * Math.abs(expected)) {
                            throw new IllegalStateException("循环状态与 PyTorch 不一致，步 " + step + " 差值 " + diff);
                        }
                        maxDiff = Math.max(diff, maxDiff);
                        feedback.putFloat(value);
                    }
                }
            }
            if (in.read() != -1) throw new IllegalStateException("自检数据有多余条目");
            return "parity_ok steps=" + steps + " actions=" + actions + " max_abs_diff=" + maxDiff;
        }
    }
}
