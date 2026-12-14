use std::process::ExitCode;
use tessera_load::live::{Config, USAGE};

fn main() -> ExitCode {
    let config = match Config::parse(std::env::args().skip(1)) {
        Ok(config) => config,
        Err(e) => {
            eprintln!("tessera-live-bench: {e}\n{USAGE}");
            return ExitCode::from(2);
        }
    };
    match tessera_load::live::run(&config) {
        Ok(report) => {
            println!(
                "{}",
                serde_json::to_string_pretty(&report).expect("plain data")
            );
            if report.failed() {
                ExitCode::FAILURE
            } else {
                ExitCode::SUCCESS
            }
        }
        Err(e) => {
            eprintln!("tessera-live-bench: {e}");
            ExitCode::FAILURE
        }
    }
}
