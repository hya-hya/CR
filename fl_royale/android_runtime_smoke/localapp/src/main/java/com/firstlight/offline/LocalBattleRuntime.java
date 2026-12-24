package com.firstlight.offline;

import android.app.Activity;
import android.app.AlertDialog;
import android.content.Context;
import android.content.SharedPreferences;
import android.text.InputType;
import android.util.Log;
import android.widget.EditText;
import com.chaquo.python.Python;
import com.chaquo.python.PyObject;
import com.chaquo.python.android.AndroidPlatform;
import org.json.JSONArray;
import org.json.JSONObject;
import java.nio.charset.StandardCharsets;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.atomic.AtomicBoolean;

/** Entire match worker lives in the APK. JNI only exchanges bounded messages. */
public final class LocalBattleRuntime {
    private static final String TAG="FirstlightLocal";
    private static final AtomicBoolean started=new AtomicBoolean();
    private static final ExecutorService worker=Executors.newSingleThreadExecutor(task -> {
        Thread thread=new Thread(task,"firstlight-local-battle"); thread.setDaemon(true); return thread;
    });
    private static volatile Activity activity;
    private static boolean callbacksRegistered;
    private static Context application;
    private static PyObject module;
    private static String schema;
    private static RecurrentPolicySession recurrent;
    private static GameOrtBootstrap.PolicyLease lease;
    private static String matchConfiguration;
    private static String homeFixture;
    private static volatile long activeGeneration, abandonedGeneration, endedGeneration;
    private static AlertDialog resultDialog, leaveDialog, renameDialog;

    public static void start(Context context) {
        if(!(context instanceof Activity) || context==activity) return;
        if(activity!=null) detach(activity);
        activity=(Activity)context;
        nativeAttach();
        if(!callbacksRegistered) activity.getApplication().registerActivityLifecycleCallbacks(new android.app.Application.ActivityLifecycleCallbacks() {
            public void onActivityCreated(Activity value,android.os.Bundle state) {}
            public void onActivityStarted(Activity value) {}
            public void onActivityResumed(Activity value) { if(value==activity) nativeSetForeground(true); }
            public void onActivityPaused(Activity value) { if(value==activity) nativeSetForeground(false); }
            public void onActivityStopped(Activity value) {}
            public void onActivitySaveInstanceState(Activity value,android.os.Bundle state) {}
            public void onActivityDestroyed(Activity value) { detach(value); }
        });
        callbacksRegistered=true;
        if(!started.compareAndSet(false,true)) return;
        Context app=context.getApplicationContext();
        application=app;
        // 推迟至 GameApp.onCreate/createGameMain 返回后再启动 Chaquopy ARM64 线程，
        // 避免在 Waydroid libndk_translation 下与 createGameMain 并发 vfork 死锁。
        new android.os.Handler(android.os.Looper.getMainLooper()).postDelayed(() -> worker.execute(() -> {
            try {
                long began=System.nanoTime();
                if(!Python.isStarted()) Python.start(new AndroidPlatform(app));
                Python py=Python.getInstance();
                py.getModule("os").get("environ").callAttr("__setitem__","OPENBLAS_NUM_THREADS","1");
                module=py.getModule("mobile_fair");
                String fixture=module.callAttr("create_match","[26000000,26000001,26000005,28000001,28000000,26000003,26000014,26000018]",PolicyModelCatalog.DEFAULT_ID).toString();
                homeFixture=withPlayerName(fixture,playerName());
                nativeBootReady(homeFixture);
                Log.i(TAG,"Offline runtime ready ms="+(System.nanoTime()-began)/1e6);
                try {
                    module.callAttr("prewarm");
                } catch(Exception error) {
                    Log.w(TAG,"AI 预加载失败，对战时重新加载",error);
                }
                if (AiDeckSettings.fixed(PolicyModelCatalog.DEFAULT_ID)) {
                    py.getModule("replay_policy").get("Hog26Policy").callAttr("load",app.getPackageResourcePath());
                    Log.i(TAG,"Hog26 已校验并加载速猪局势模型");
                }
            } catch(Throwable error) { started.set(false); Log.e(TAG,"Offline bootstrap failed",error); showResult(0,-2); }
        }), 800);
    }

    private static void detach(Activity value) {
        if(value!=activity) return;
        activity=null;
        long generation=activeGeneration;
        if(generation!=0) {
            abandonedGeneration=generation;
            activeGeneration=0;
            nativeAbort(generation);
        }
        BattlePickerRouter.cancelPending();
        updatePlayerDeck("");
        for(AlertDialog dialog:new AlertDialog[]{resultDialog,leaveDialog,renameDialog})
            if(dialog!=null && dialog.isShowing()) dialog.dismiss();
        resultDialog=leaveDialog=renameDialog=null;
    }

    public static void prepareMatch(long request,String aiId,String deck) {
        worker.execute(() -> {
            try {
                JSONObject config;
                if (AiDeckSettings.fixed(aiId)) {
                    Python.getInstance().getModule("replay_policy").get("Hog26Policy")
                            .callAttr("load",application.getPackageResourcePath());
                    config=new JSONObject();
                } else {
                    GameOrtBootstrap.PolicyLease selected=GameOrtBootstrap.acquire();
                    if(selected.policy==null || !aiId.equals(selected.aiId) || !GameOrtBootstrap.isCurrent(selected))
                        throw new IllegalStateException("Selected policy changed");
                    config=new JSONObject(selected.policy.schemaJson());
                }
                String opponent=AiDeckSettings.savedDeck(application,aiId);
                schema=config.put("opponentId",aiId).put("apkPath",application.getPackageResourcePath()).toString();
                String defaultDeck=null;
                String opponentName=null;
                for(AiOpponentPicker.Choice choice:AiOpponentPicker.readCatalog(application.getAssets()).choices)
                    if(choice.id.equals(aiId)) { opponentName=choice.label; defaultDeck=choice.deck; break; }
                if(opponentName==null) throw new IllegalArgumentException("Unknown AI id: "+aiId);
                String fixture=withPlayerName(module.callAttr("create_match",deck,aiId,opponent,defaultDeck).toString(),playerName());
                JSONObject configuration=new JSONObject(fixture);
                JSONObject battle=configuration.getJSONObject("battle");
                battle.getJSONObject("avatar1").put("name",opponentName);
                fixture=configuration.toString();
                matchConfiguration=fixture;
                nativeSubmitMatch(request,fixture);
                JSONObject home=battle.getJSONArray("hbd").getJSONObject(0);
                Log.i(TAG,"Local fixture ready ai="+aiId+" equipment="+new JSONObject()
                    .put("ai_name",opponentName)
                    .put("ai_forms",battle.getJSONObject("deck1").optJSONObject("cf"))
                    .put("human_tower",battle.getJSONObject("deck0").getJSONArray("sc").getJSONObject(0).getInt("d"))
                    .put("ai_tower",battle.getJSONObject("deck1").getJSONArray("sc").getJSONObject(0).getInt("d"))
                    .put("emote_slots",home.getJSONObject("em").optJSONArray("de"))
                    .put("skins",home.getJSONObject("sk").optJSONArray("os")==null?0:home.getJSONObject("sk").getJSONArray("os").length())
                    .put("skin",home.getJSONObject("sk").optInt("ats"))
                    .put("banner",home.getJSONObject("bn")));
            } catch(Throwable error) { Log.e(TAG,"Match preparation failed",error); showResult(0,-2); }
        });
    }

    public static void onNativeBattleCreated(long generation) {
        activeGeneration=generation;
        worker.execute(() -> {
            try {
                if (!AiDeckSettings.fixed(new JSONObject(schema).getString("opponentId"))) {
                    lease=GameOrtBootstrap.acquire();
                    if(lease.policy==null) throw new IllegalStateException("Policy unavailable");
                    recurrent=new RecurrentPolicySession(lease.policy);
                    recurrent.beginBattle(generation,new JSONObject(matchConfiguration).getLong("rndSeed")).get();
                }
                String result=module.callAttr("run_device_match",generation,schema,matchConfiguration).toString();
                Log.i(TAG,"Battle completed "+result);
            } catch(Throwable error) {
                if(abandonedGeneration==generation) Log.i(TAG,"Battle left generation="+generation);
                else if(endedGeneration==generation) Log.i(TAG,"Finalized battle worker closed generation="+generation);
                else {
                    Log.e(TAG,"Battle pipeline failed generation="+generation,error);
                    nativeAbort(generation); showResult(generation,-2);
                }
            } finally { if(recurrent!=null) recurrent.abortBattle(generation); recurrent=null; lease=null; }
        });
    }

    public static String infer(long generation,long tick,byte[][] inputs) throws Exception {
        if(recurrent==null || !GameOrtBootstrap.isCurrent(lease)) throw new IllegalStateException("Policy changed");
        RecurrentPolicySession.Decision decision=recurrent.submitStep(generation,tick,inputs).get();
        if(!recurrent.isCurrent(decision)) throw new IllegalStateException("Stale decision");
        OnDeviceOrtPolicy.StepResult result=decision.policy;
        if(tick%100==0 || result.microActionCount>0)
            Log.i(TAG,"AI decision tick="+tick+" actions="+result.microActionCount+" inference_ms="+result.forwardNanos/1e6);
        return result.toJson();
    }

    public static void showResult(long generation,int winner) {
        if(generation>0 && winner!=-2 && winner!=-3) endedGeneration=generation;
        Activity current=activity;
        if(current==null || current.isFinishing()) return;
        current.runOnUiThread(() -> {
            if(current!=activity || current.isDestroyed()) return;
            if(generation!=0 && (generation!=activeGeneration || generation==abandonedGeneration)) return;
            if(resultDialog!=null && resultDialog.isShowing()) return;
            if(leaveDialog!=null) leaveDialog.dismiss();
            String title=winner==-3?"Deck incomplete":winner==-2?"Local battle unavailable":winner==0?"Victory":winner==1?"Defeat":winner==-1?"Draw":"Result unknown";
            String message=winner==-3?"Add eight different cards to your deck.":winner==-2?"Details were saved in the device log.":"The offline battle has ended.";
            resultDialog=new AlertDialog.Builder(current,android.R.style.Theme_Material_Light_Dialog_Alert).setTitle(title).setMessage(message).setCancelable(false)
                .setPositiveButton(generation==0?"OK":"Return to Lobby",(dialog,which) -> {
                    if(generation!=0) { activeGeneration=0; nativeReturnHome(); }
                }).show();
        });
    }

    /** Android Back leaves an offline battle without asking a server to close it. */
    public static boolean onBackPressed() {
        long generation=activeGeneration;
        if(generation==0 || activity==null) return false;
        if(resultDialog!=null && resultDialog.isShowing() || leaveDialog!=null && leaveDialog.isShowing()) return true;
        leaveDialog=new AlertDialog.Builder(activity,android.R.style.Theme_Material_Light_Dialog_Alert)
            .setTitle("Leave this battle?").setMessage("You can choose an AI and start a new battle from the lobby.")
            .setNegativeButton("Keep Playing",null)
            .setPositiveButton("Return to Lobby",(dialog,which) -> {
                abandonedGeneration=generation; activeGeneration=0; nativeReturnHome();
            }).show();
        return true;
    }

    public static void recordNativePlay(long generation,int owner,int tick,int cardId) {
        Log.i(TAG,"Native card consumed generation="+generation+" owner="+owner+" tick="+tick+" card="+cardId);
    }

    public static void showOfflineFeatureNotice() {
        Activity current=activity;
        if(current!=null) current.runOnUiThread(() -> android.widget.Toast.makeText(current,
            "Edit your deck and battle AI offline",android.widget.Toast.LENGTH_SHORT).show());
    }

    public static void updatePlayerDeck(String deck) { AiDeckSettings.updatePlayerDeck(deck); }

    /** Called with a fresh immutable deck from the native Decks button. */
    public static void useCurrentDeckForAllAi(String deck) {
        Activity current=activity;
        if(current==null || current.isFinishing()) return;
        current.runOnUiThread(() -> {
            if(current!=activity || current.isDestroyed()) return;
            String message;
            try {
                AiOpponentPicker.Catalog catalog=AiOpponentPicker.readCatalog(current.getAssets());
                if(catalog.choices.size()==1 && AiDeckSettings.fixed(catalog.defaultId)) {
                    android.widget.Toast.makeText(current,"The Hog specialist uses a fixed 2.6 Hog Cycle deck",android.widget.Toast.LENGTH_SHORT).show();
                    return;
                }
                boolean saved=AiDeckSettings.saveForAll(current,catalog,deck);
                message=saved?"Current deck saved for customizable AI opponents":"Could not save. Try again.";
                if(saved) Log.i(TAG,"AI deck saved for all models count="+catalog.choices.size()+
                    " deck="+AiDeckSettings.savedDeck(current,catalog.defaultId));
            } catch(org.json.JSONException invalid) {
                message="Add eight cards and a Tower Troop first";
            } catch(Exception error) {
                Log.e(TAG,"Saving deck for all AI failed",error);
                message="Could not save. Try again.";
            }
            android.widget.Toast.makeText(current,message,android.widget.Toast.LENGTH_SHORT).show();
        });
    }

    private static SharedPreferences profilePreferences() {
        return application.getSharedPreferences("firstlight_profile_v1",Context.MODE_PRIVATE);
    }

    private static String playerName() {
        return profilePreferences().getString("player_name","Local Human");
    }

    private static String withPlayerName(String fixture,String name) throws org.json.JSONException {
        JSONObject json=new JSONObject(fixture);
        json.getJSONObject("battle").getJSONObject("avatar0").put("name",name);
        return json.toString();
    }

    /** Settings rename is local: persist first, then update the live native profile. */
    public static void showRenamePlayer() {
        Activity current=activity;
        if(current==null || current.isFinishing()) return;
        current.runOnUiThread(() -> {
            if(current!=activity || current.isDestroyed()) return;
            if(activeGeneration!=0 || renameDialog!=null && renameDialog.isShowing()) return;
            EditText input=new EditText(current);
            input.setSingleLine(true);
            input.setInputType(InputType.TYPE_CLASS_TEXT | InputType.TYPE_TEXT_FLAG_CAP_WORDS);
            input.setText(playerName());
            input.setSelectAllOnFocus(true);
            int inset=(int)(24*current.getResources().getDisplayMetrics().density);
            android.widget.FrameLayout container=new android.widget.FrameLayout(current);
            container.setPadding(inset,0,inset,0);
            container.addView(input);
            AlertDialog dialog=new AlertDialog.Builder(current,android.R.style.Theme_Material_Light_Dialog_Alert)
                .setTitle("Change Name").setMessage("Your name is saved on this device and shown in the lobby and in battles.")
                .setView(container).setNegativeButton("Cancel",null).setPositiveButton("Save",null).create();
            renameDialog=dialog;
            dialog.setOnShowListener(ignored -> dialog.getButton(AlertDialog.BUTTON_POSITIVE).setOnClickListener(button -> {
                String name=input.getText().toString().trim();
                boolean valid=!name.isEmpty() && name.codePointCount(0,name.length())<=16;
                for(int i=0;i<name.length();i++) if(Character.isISOControl(name.charAt(i))) valid=false;
                if(!valid) { input.setError("Enter a name with 1–16 characters"); return; }
                dialog.getButton(AlertDialog.BUTTON_POSITIVE).setEnabled(false);
                dialog.getButton(AlertDialog.BUTTON_NEGATIVE).setEnabled(false);
                dialog.setCancelable(false);
                worker.execute(() -> {
                    try {
                        String updated=withPlayerName(homeFixture,name);
                        if(!profilePreferences().edit().putString("player_name",name).commit())
                            throw new java.io.IOException("Could not save local profile");
                        homeFixture=updated;
                        nativeBootReady(updated);
                        nativeRenamePlayer(name);
                        current.runOnUiThread(dialog::dismiss);
                        Log.i(TAG,"Local player name saved");
                    } catch(Throwable error) {
                        Log.e(TAG,"Local rename failed",error);
                        current.runOnUiThread(() -> {
            if(current!=activity || current.isDestroyed()) return;
                            input.setError("Could not save. Try again.");
                            dialog.getButton(AlertDialog.BUTTON_POSITIVE).setEnabled(true);
                            dialog.getButton(AlertDialog.BUTTON_NEGATIVE).setEnabled(true);
                            dialog.setCancelable(true);
                        });
                    }
                });
            }));
            dialog.show();
        });
    }

    private static native void nativeAttach();
    private static native void nativeBootReady(String fixture);
    private static native void nativeRenamePlayer(String name);
    private static native void nativeSubmitMatch(long request,String fixture);
    public static native String nextFrame(long generation,int tick);
    public static native String queueAction(long generation,int observed,int due,int hand,int expectedCard,int x,int y,
                                           boolean ability,int objectIndex,int secondaryIndex);
    private static native void nativeReturnHome();
    private static native void nativeAbort(long generation);
    private static native void nativeSetForeground(boolean foreground);
}
