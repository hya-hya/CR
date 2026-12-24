package com.firstlight.offline;

import android.app.Activity;
import android.app.AlertDialog;
import android.content.Context;
import android.content.SharedPreferences;
import android.widget.Toast;
import org.json.JSONArray;
import org.json.JSONObject;

/** An independent, persistent copy of a deck edited in the native Collection. */
public final class AiDeckSettings {
    private static final String PREFS="firstlight_ai_decks_v1";
    private static volatile String playerDeck="";
    private AiDeckSettings() {}

    public static void updatePlayerDeck(String value) { playerDeck=value; }
    public static boolean fixed(String id) { return "hog26_tactics".equals(id); }
    public static String savedDeck(Context context,String id) {
        if(fixed(id)) return "";
        return context.getSharedPreferences(PREFS,Context.MODE_PRIVATE).getString(id,"");
    }
    private static String equipmentJson(String value) throws org.json.JSONException {
        JSONObject deck=new JSONObject(value);
        JSONArray cards=deck.getJSONArray("cards");
        if(cards.length()!=8 || deck.getJSONArray("active").length()!=8)
            throw new org.json.JSONException("Incomplete deck");
        for(int i=0;i<8;i++) for(int j=0;j<i;j++)
            if(cards.getInt(i)==cards.getInt(j)) throw new org.json.JSONException("Duplicate card");
        deck.getInt("tower");
        deck.remove("cosmetics");
        deck.remove("slot");
        return deck.toString();
    }
    /** Snapshot the native editor once and persist the same equipment for every model. */
    public static boolean saveForAll(Context context,AiOpponentPicker.Catalog catalog,String value)
            throws org.json.JSONException {
        String equipment=equipmentJson(value);
        SharedPreferences.Editor edit=context.getSharedPreferences(PREFS,Context.MODE_PRIVATE).edit();
        for(AiOpponentPicker.Choice choice:catalog.choices) if(!fixed(choice.id)) edit.putString(choice.id,equipment);
        return edit.commit();
    }
    private static String summary(String value) {
        if(value.isEmpty()) return "Add eight different cards to complete the deck";
        try {
            JSONObject deck=new JSONObject(value);
            JSONArray names=deck.getJSONArray("names"), forms=deck.getJSONArray("active");
            StringBuilder text=new StringBuilder();
            for(int i=0;i<names.length();i++) {
                if(i>0) text.append(i%2==0?"\n":" · ");
                text.append(names.getString(i));
                if(forms.getInt(i)==1) text.append(" [Evolution]");
                if(forms.getInt(i)==2) text.append(" [Hero]");
            }
            int tower=deck.optInt("tower",159000000);
            text.append("\nTower Troop: ").append(tower==159000001?"Cannoneer":tower==159000002?"Dagger Duchess":
                tower==159000004?"Royal Chef":"Tower Princess");
            return text.toString();
        } catch(Exception invalid) { return "Deck unavailable. Save it again."; }
    }
    static String status(Context context,AiOpponentPicker.Choice choice) {
        if(fixed(choice.id)) return "Two Evolutions · Hero · Tower Princess";
        if(!savedDeck(context,choice.id).isEmpty()) return "Custom Deck";
        return choice.deck.equals("hog26") ? "Default Hog Cycle" : "Mirror Player";
    }
    static void show(Activity activity,AiOpponentPicker.Catalog catalog,Runnable onChanged) {
        if(catalog.choices.size()==1) {
            edit(activity,catalog.choices.get(0),onChanged);
            return;
        }
        String[] labels=new String[catalog.choices.size()];
        for(int i=0;i<labels.length;i++) {
            AiOpponentPicker.Choice choice=catalog.choices.get(i);
            labels[i]=choice.label+" · "+status(activity,choice);
        }
        new AlertDialog.Builder(activity,android.R.style.Theme_Material_Light_Dialog_Alert)
            .setTitle("Configure AI Deck")
            .setItems(labels,(dialog,index) -> edit(activity,catalog.choices.get(index),onChanged))
            .setNegativeButton("Close",null).show();
    }
    private static void edit(Activity activity,AiOpponentPicker.Choice choice,Runnable onChanged) {
        if(fixed(choice.id)) {
            Toast.makeText(activity,choice.description,Toast.LENGTH_SHORT).show();
            return;
        }
        final String current=playerDeck;
        String validated;
        try {
            validated=equipmentJson(current);
        } catch(org.json.JSONException invalid) {
            validated=null;
        }
        final String equipment=validated;
        String saved=savedDeck(activity,choice.id);
        String fallback=choice.deck.equals("hog26")?"Default 2.6 Hog Cycle deck":"Mirror the player’s deck";
        String message="Current AI deck:\n"+(saved.isEmpty()?fallback:summary(saved))+
            "\n\nCurrent player deck:\n"+summary(current)+
            "\n\nEdit a deck in Collection → Decks, then come back here to save it for the AI. The AI keeps its own cards, forms, and Tower Troop when you switch your deck.";
        AlertDialog dialog=new AlertDialog.Builder(activity,android.R.style.Theme_Material_Light_Dialog_Alert)
            .setTitle(choice.label+" · AI Deck").setMessage(message)
            .setPositiveButton("Save Current Deck for AI",(ignored,which) -> {
                if(equipment==null || !current.equals(playerDeck)) {
                    Toast.makeText(activity,"The deck changed. Review it and try again.",Toast.LENGTH_SHORT).show();
                    return;
                }
                boolean ok=activity.getSharedPreferences(PREFS,Context.MODE_PRIVATE).edit().putString(choice.id,equipment).commit();
                if(ok) onChanged.run();
                Toast.makeText(activity,ok?"AI deck saved separately":"Could not save. Try again.",Toast.LENGTH_SHORT).show();
            })
            .setNeutralButton("Restore Default",(ignored,which) -> {
                boolean ok=activity.getSharedPreferences(PREFS,Context.MODE_PRIVATE).edit().remove(choice.id).commit();
                if(ok) onChanged.run();
                Toast.makeText(activity,ok?"Default deck restored":"Could not save. Try again.",Toast.LENGTH_SHORT).show();
            }).setNegativeButton("Cancel",null).create();
        dialog.show();
        dialog.getButton(AlertDialog.BUTTON_POSITIVE).setEnabled(equipment!=null);
        dialog.getButton(AlertDialog.BUTTON_NEUTRAL).setEnabled(!saved.isEmpty());
    }
}
