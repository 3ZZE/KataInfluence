//! Android: the engine ships in the APK as `lib/arm64-v8a/libkatago.so` (an executable named like a library, so
//! the installer extracts it to the app's native library dir, the one place an app may exec from), the model and
//! config as assets, copied to the app's files dir on start since katago needs real file paths.

use macroquad::file::load_file;

/// Asset names; aapt would un-gzip an asset named `*.gz`.
const MODEL_ASSET: &str = "model.kata";
const MODEL: &str = "model.bin.gz";
const CONFIG: &str = "gtp.cfg";

/// Directory of this app's own `libinfluence_gui.so`, read from `/proc/self/maps`.
fn native_lib_dir() -> Result<String, String> {
    let maps = std::fs::read_to_string("/proc/self/maps").map_err(|e| format!("/proc/self/maps: {e}"))?;
    maps.lines()
        .filter_map(|l| l.split_whitespace().nth(5))
        .find(|p| p.ends_with("/libinfluence_gui.so"))
        .and_then(|p| p.rsplit_once('/'))
        .map(|(dir, _)| dir.to_string())
        .ok_or_else(|| "libinfluence_gui.so not found in /proc/self/maps".to_string())
}

/// `/data/data/<package>/files`, the package being the process name.
fn files_dir() -> Result<String, String> {
    let cmdline = std::fs::read("/proc/self/cmdline").map_err(|e| format!("/proc/self/cmdline: {e}"))?;
    let package = String::from_utf8_lossy(cmdline.split(|&b| b == 0).next().unwrap_or_default()).to_string();
    let dir = format!("/data/data/{package}/files");
    std::fs::create_dir_all(&dir).map_err(|e| format!("{dir}: {e}"))?;
    Ok(dir)
}

/// Copies an asset to `dir/name` unless a file of the same size is already there.
async fn install_asset(asset: &str, dir: &str, name: &str) -> Result<(), String> {
    let data = load_file(asset).await.map_err(|e| format!("asset {asset}: {e}"))?;
    let path = format!("{dir}/{name}");
    if std::fs::metadata(&path).is_ok_and(|m| m.len() == data.len() as u64) {
        return Ok(());
    }
    let tmp = format!("{path}.tmp");
    std::fs::write(&tmp, &data).and_then(|_| std::fs::rename(&tmp, &path)).map_err(|e| format!("{path}: {e}"))
}

/// Installs the model and config and returns the engine command line. Also makes the files dir the current
/// dir, for the config's relative `logDir`.
pub async fn engine_command() -> Result<String, String> {
    let lib = native_lib_dir()?;
    let files = files_dir()?;
    install_asset(MODEL_ASSET, &files, MODEL).await?;
    install_asset(CONFIG, &files, CONFIG).await?;
    std::env::set_current_dir(&files).map_err(|e| format!("{files}: {e}"))?;
    Ok(format!("{lib}/libkatago.so gtp -model {files}/{MODEL} -config {files}/{CONFIG}"))
}
