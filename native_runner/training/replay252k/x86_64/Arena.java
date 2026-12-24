import android.content.res.AssetManager;
import java.io.File;
import java.io.InputStream;
public final class Arena {
    private static native int run(AssetManager assets);
    public static void main(String[] args) throws Exception {
        try (AssetManager assets = AssetManager.class.getConstructor().newInstance()) {
            int cookie = (int) AssetManager.class.getMethod("addAssetPath", String.class)
                            .invoke(assets, args[0] + "/split_install_time_asset_pack.apk");
            if (cookie == 0) throw new IllegalArgumentException("资源包加载失败");
            try (InputStream in = assets.open("data_manifest.toml")) {
                if (in.available() <= 0) throw new IllegalArgumentException("原始资源清单为空");
            }
            System.load(new File("arena.so").getCanonicalPath());
            System.exit(run(assets));
        }
    }
}
