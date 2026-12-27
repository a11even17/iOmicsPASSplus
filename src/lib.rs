mod config;
pub mod table;

pub use config::Config;
pub mod discovery;
pub mod enrichment;
mod math;
mod matrix;
pub mod network;
mod output;
pub mod predict;
pub mod prior;
pub mod report;
mod stats;
pub mod summary;
mod tulip;

pub use tulip::export_tulip;

// cargo builds the executable, init only needs to set up the project folders
pub fn init(directory: &std::path::Path) -> anyhow::Result<()> {
    use anyhow::Context;
    for name in [
        "bin",
        "Input",
        "Output",
        "iOmicsPASS/inputFiles",
        "iOmicsPASS/Output",
    ] {
        let path = directory.join(name);
        std::fs::create_dir_all(&path).with_context(|| format!("creating {}", path.display()))?;
    }
    Ok(())
}
