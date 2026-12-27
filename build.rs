fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    #[cfg(feature = "reference-lapack")]
    reference_lapack();
}

// use the same lapack as the reference installation when reproducibility needs it
#[cfg(feature = "reference-lapack")]
fn reference_lapack() {
    use std::path::PathBuf;
    use std::process::Command;
    println!("cargo:rerun-if-env-changed=R_HOME");
    let home = std::env::var_os("R_HOME").map(PathBuf::from).or_else(|| {
        let output = Command::new("R").arg("RHOME").output().ok()?;
        output
            .status
            .success()
            .then(|| PathBuf::from(String::from_utf8_lossy(&output.stdout).trim()))
    });
    if let Some(home) = home {
        let dir = home.join("lib");
        if ["libRlapack.dylib", "libRlapack.so"]
            .iter()
            .any(|name| dir.join(name).exists())
        {
            println!("cargo:rustc-link-search=native={}", dir.display());
            println!("cargo:rustc-link-lib=dylib=Rlapack");
            return;
        }
    }
    // linux distributions commonly build r with the system lapack
    println!("cargo:rustc-link-lib=dylib=lapack");
}
