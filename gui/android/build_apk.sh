#!/bin/bash
# Builds android/build/influence.apk: the GUI (cargo quad-apk) plus katago with the Eigen backend, both arm64,
# in the notfl3/cargo-apk docker image.
#
#   android/build_apk.sh <model.bin.gz>
#
# EIGEN_DIR: Eigen 3.4 source dir (with Eigen/ and unsupported/), default below.
# katago is added to the APK as lib/arm64-v8a/libkatago.so afterwards (cargo quad-apk has no option for extra
# native files), then the APK is aligned and signed again with android/build/debug.keystore.
set -euo pipefail
[ $# -eq 1 ] || { echo "usage: $0 <model.bin.gz>" >&2; exit 2; }
MODEL=$(realpath "$1")
[ -f "$MODEL" ] || { echo "$1: no such file" >&2; exit 1; }
GUI=$(cd "$(dirname "$0")/.." && pwd)
CPP=$(cd "$GUI/../cpp" && pwd)
EIGEN_DIR=${EIGEN_DIR:-$HOME/chess/lc0build/lc0/subprojects/eigen-3.4.0}
IMAGE=notfl3/cargo-apk
OUT=$GUI/android/build
mkdir -p "$OUT/katago" "$OUT/eigencfg" "$OUT/home" "$OUT/cargo" "$GUI/android/assets"

# katago's CMakeLists wants find_package(Eigen3); the source dir has no config, so give it one
cat > "$OUT/eigencfg/Eigen3Config.cmake" <<'EOF'
set(EIGEN3_INCLUDE_DIRS /eigen)
set(Eigen3_FOUND TRUE)
EOF

rm -f "$GUI/android/assets/"*
# not *.gz, aapt would un-gzip it
cp "$MODEL" "$GUI/android/assets/model.kata"
cp "$GUI/android/gtp.cfg" "$GUI/android/assets/gtp.cfg"

# the image's cargo-quad-apk is built on cargo 0.62, which does not read lock file v4; v3 is the same for
# registry-only dependencies
rm -rf "$OUT/gui" && mkdir -p "$OUT/gui/android"
cp -r "$GUI/src" "$GUI/fonts" "$GUI/Cargo.toml" "$OUT/gui/"
cp -r "$GUI/android/assets" "$OUT/gui/android/"
sed 's/^version = 4$/version = 3/' "$GUI/Cargo.lock" > "$OUT/gui/Cargo.lock"

docker run --rm -u "$(id -u):$(id -g)" -e HOME=/out/home -e CARGO_HOME=/out/cargo \
  -v "$CPP":/cpp:ro -v "$EIGEN_DIR":/eigen:ro -v "$OUT":/out "$IMAGE" bash -c '
set -euo pipefail
MAKE=$NDK_HOME/prebuilt/linux-x86_64/bin/make
BIN=$NDK_HOME/toolchains/llvm/prebuilt/linux-x86_64/bin

cd /out/katago
# bionic only defines BYTE_ORDER (needed by core/sha2.cpp) in <endian.h>
cmake /cpp -G "Unix Makefiles" -DCMAKE_MAKE_PROGRAM=$MAKE \
  -DCMAKE_TOOLCHAIN_FILE=$NDK_HOME/build/cmake/android.toolchain.cmake -DANDROID_ABI=arm64-v8a \
  -DANDROID_PLATFORM=android-24 -DANDROID_STL=c++_static -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_FLAGS="-include endian.h" -DUSE_BACKEND=EIGEN -DNO_GIT_REVISION=1 \
  -DEigen3_DIR=/out/eigencfg -DCMAKE_FIND_ROOT_PATH_MODE_PACKAGE=BOTH > cmake.log
$MAKE -j$(nproc) katago > make.log 2>&1 || { grep -B2 -A5 error: make.log; exit 1; }

cd /out/gui
# the image'"'"'s rust 1.79 is too old for current macroquad dependencies; a newer toolchain is cached in /out/rustup
export RUSTUP_HOME=/out/rustup RUSTUP_TOOLCHAIN=stable
[ -d $RUSTUP_HOME/toolchains ] || rustup toolchain install stable --profile minimal --target aarch64-linux-android
cargo quad-apk build --release
APK=target/android-artifacts/release/apk/influence-gui.apk

rm -rf /out/apk && mkdir -p /out/apk/lib/arm64-v8a && cd /out/apk
$BIN/llvm-strip -o lib/arm64-v8a/libkatago.so /out/katago/katago
cp /out/gui/$APK unsigned.apk
OLD_SIG=$(unzip -Z1 unsigned.apk | grep "^META-INF/" || true)
[ -z "$OLD_SIG" ] || aapt remove unsigned.apk $OLD_SIG
# cargo quad-apk names the library after the package (libinfluence-gui.so) but its MainActivity loads
# libinfluence_gui.so
unzip -q -o unsigned.apk lib/arm64-v8a/libinfluence-gui.so
mv lib/arm64-v8a/libinfluence-gui.so lib/arm64-v8a/libinfluence_gui.so
aapt remove unsigned.apk lib/arm64-v8a/libinfluence-gui.so
aapt add unsigned.apk lib/arm64-v8a/libkatago.so lib/arm64-v8a/libinfluence_gui.so > /dev/null
zipalign -f -p 4 unsigned.apk aligned.apk
KS=/out/debug.keystore
[ -f $KS ] || keytool -genkeypair -keystore $KS -storepass android -alias androiddebugkey -keypass android \
  -keyalg RSA -validity 10000 -dname "CN=Android Debug,O=Android,C=US" > /dev/null 2>&1
apksigner sign --ks $KS --ks-pass pass:android --out /out/influence.apk aligned.apk
'
ls -la "$OUT/influence.apk"
echo "install: adb install -r $OUT/influence.apk"
