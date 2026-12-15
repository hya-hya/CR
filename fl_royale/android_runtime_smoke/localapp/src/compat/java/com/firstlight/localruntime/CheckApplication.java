package com.firstlight.localruntime;

import android.app.Activity;
import android.app.Application;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.os.SystemClock;
import android.util.Log;
import java.io.BufferedReader;
import java.io.FileReader;
import java.io.IOException;

/** 在原始客户端所属进程核验 Android 生命周期和本进程库映射，不判断游戏状态。 */
public final class CheckApplication extends Application implements Application.ActivityLifecycleCallbacks {
    static final String CLIENT = "com.supercell.clashroyale.GameApp";
    private static final String TAG = "FLGameStartup";
    private final Handler handler = new Handler(Looper.getMainLooper());
    private Activity foreground;
    private String runId;
    private long started;

    @Override public void onCreate() {
        super.onCreate();
        registerActivityLifecycleCallbacks(this);
    }

    private boolean hasEngine() throws IOException {
        try (BufferedReader input = new BufferedReader(new FileReader("/proc/self/maps"))) {
            String line;
            while ((line = input.readLine()) != null) {
                if (line.endsWith("/libg.so")) return true;
            }
        }
        return false;
    }

    private void report() {
        if (foreground == null || foreground.isFinishing() || foreground.isDestroyed()) return;
        long elapsed = SystemClock.elapsedRealtime() - started;
        try {
            Log.i(TAG, "client_resumed id=" + runId + " abi=" + System.getProperty("os.arch")
                    + " mapped=" + hasEngine() + " elapsed_ms=" + elapsed);
        } catch (IOException | SecurityException error) {
            Log.e(TAG, "client_mapping_failed id=" + runId, error);
            return;
        }
        if (elapsed < 30000) handler.postDelayed(this::report, 2000);
    }

    @Override public void onActivityResumed(Activity activity) {
        if (!CLIENT.equals(activity.getClass().getName())) return;
        foreground = activity;
        runId = activity.getIntent().getStringExtra("check_id");
        started = SystemClock.elapsedRealtime();
        handler.post(this::report);
    }

    @Override public void onActivityPaused(Activity activity) {
        if (foreground == activity) {
            handler.removeCallbacksAndMessages(null);
            foreground = null;
            Log.i(TAG, "client_paused id=" + runId);
        }
    }

    @Override public void onActivityCreated(Activity activity, Bundle state) {}
    @Override public void onActivityStarted(Activity activity) {}
    @Override public void onActivityStopped(Activity activity) {}
    @Override public void onActivitySaveInstanceState(Activity activity, Bundle state) {}
    @Override public void onActivityDestroyed(Activity activity) {}
}
