fn main() {
    // macOS では、拡張モジュールに Python のシンボルを読み込み時に解決させる指定が要る
    pyo3_build_config::add_extension_module_link_args();
}
