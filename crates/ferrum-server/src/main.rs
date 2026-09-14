fn main() {
    if let Err(error) = ferrum_server::run_blocking(std::env::args().skip(1)) {
        eprintln!("error: {error}");
        std::process::exit(1);
    }
}
