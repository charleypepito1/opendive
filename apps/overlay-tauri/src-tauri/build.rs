#[cfg(target_os = "macos")]
fn compile_apple_speech_helper() {
    use std::env;
    use std::fs;
    use std::path::PathBuf;
    use std::process::Command;

    println!("cargo:rerun-if-changed=apple_speech_helper.swift");
    println!("cargo:rerun-if-changed=Info.plist");
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));
    let src = manifest_dir.join("apple_speech_helper.swift");
    let plist = manifest_dir.join("Info.plist");
    let out_bin = out_dir.join("opendive-apple-speech");

    let output = Command::new("/usr/bin/swiftc")
        .arg("-O")
        .arg(&src)
        .args(["-Xlinker", "-sectcreate", "-Xlinker", "__TEXT", "-Xlinker", "__info_plist", "-Xlinker"])
        .arg(&plist)
        .arg("-o")
        .arg(&out_bin)
        .output()
        .expect("failed to execute /usr/bin/swiftc for apple_speech_helper.swift");
    if !output.status.success() {
        panic!(
            "swiftc failed compiling {}:\nstdout: {}\nstderr: {}",
            src.display(),
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
    }

    let stable_dir = manifest_dir.join("target").join("apple-speech");
    fs::create_dir_all(&stable_dir).expect("failed to create target/apple-speech directory");
    let tmp_bin = stable_dir.join(format!("opendive-apple-speech.tmp.{}", std::process::id()));
    let stable_bin = stable_dir.join("opendive-apple-speech");
    fs::copy(&out_bin, &tmp_bin).expect("failed to copy opendive-apple-speech binary");
    fs::rename(&tmp_bin, &stable_bin).expect("failed to install opendive-apple-speech binary");
}

#[cfg(target_os = "windows")]
const WINDOWS_PER_MONITOR_V2_MANIFEST: &str = r#"<assembly xmlns="urn:schemas-microsoft-com:asm.v1" manifestVersion="1.0">
  <dependency>
    <dependentAssembly>
      <assemblyIdentity
        type="win32"
        name="Microsoft.Windows.Common-Controls"
        version="6.0.0.0"
        processorArchitecture="*"
        publicKeyToken="6595b64144ccf1df"
        language="*"
      />
    </dependentAssembly>
  </dependency>
  <application xmlns="urn:schemas-microsoft-com:asm.v3">
    <windowsSettings>
      <dpiAwareness xmlns="http://schemas.microsoft.com/SMI/2016/WindowsSettings">PerMonitorV2</dpiAwareness>
    </windowsSettings>
  </application>
</assembly>
"#;

fn main() {
    #[cfg(target_os = "macos")]
    compile_apple_speech_helper();

    #[cfg(target_os = "windows")]
    {
        let attrs = tauri_build::Attributes::new().windows_attributes(
            tauri_build::WindowsAttributes::new().app_manifest(WINDOWS_PER_MONITOR_V2_MANIFEST),
        );
        tauri_build::try_build(attrs).expect("failed to run tauri-build with PerMonitorV2 manifest");
    }
    #[cfg(not(target_os = "windows"))]
    tauri_build::build();
}
