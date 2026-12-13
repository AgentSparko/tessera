//! Every registry's metrics as Prometheus text.

use crate::http::Response;

crate::endpoint!("GET", "/metrics" => |_| metrics());

pub(crate) fn metrics() -> Response {
    let bytes = tessera_engine::metrics::text().into_bytes();
    crate::full("text/plain; version=0.0.4", bytes)
}
