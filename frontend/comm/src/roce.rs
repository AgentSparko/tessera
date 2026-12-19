//! RoCE ports by device name, with GID indexes from sysfs.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::net::Ipv4Addr;
use std::path::{Path, PathBuf};
use tessera_engine::comm::{Error, Fabric, Port};

const SYSFS: &str = "/sys/class/infiniband";

/// `device` or `device:gid`. Without a GID, the first IPv4 one.
pub fn port(spec: &str) -> Result<Port, Error> {
    let (device, gid) = match spec.split_once(':') {
        Some((device, gid)) => {
            let gid = gid
                .parse()
                .map_err(|_| Error::Fit(format!("GID index `{gid}`")))?;
            (device, gid)
        }
        None => (spec, pick(spec, &gids(Path::new(SYSFS), spec)?)?),
    };
    Ok(Port {
        device: device.to_string(),
        gid,
        tclass: 0,
    })
}

/// Comma-separated specs, in lane order.
pub fn ports(specs: &str) -> Result<Vec<Port>, Error> {
    specs.split(',').map(port).collect()
}

/// Active RoCE v2 IPv4 addresses with PCIe root.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn roce_ports() -> BTreeMap<Ipv4Addr, (Port, usize)> {
    roce_ports_in(Path::new(SYSFS))
}

/// Active RoCE v2 IPv4 ports under sysfs `root`.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn roce_ports_in(root: &Path) -> BTreeMap<Ipv4Addr, (Port, usize)> {
    let Ok(entries) = fs::read_dir(root) else {
        return BTreeMap::new();
    };
    let mut devs: Vec<String> = entries
        .flatten()
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .collect();
    devs.sort();
    let mut rows = Vec::new();
    let mut doms = BTreeSet::new();
    for dev in devs {
        let state = fs::read_to_string(root.join(&dev).join("ports/1/state")).unwrap_or_default();
        if !state.contains("ACTIVE") {
            continue;
        }
        let Ok(found) = gids(root, &dev) else {
            continue;
        };
        let dom = pci_domain(root, &dev);
        for (gid, addr) in found {
            if !addr.is_unspecified() {
                doms.insert(dom.clone());
                rows.push((
                    addr,
                    Port {
                        device: dev.clone(),
                        gid,
                        tclass: 0,
                    },
                    dom.clone(),
                ));
            }
        }
    }
    let doms: Vec<String> = doms.into_iter().collect();
    let mut out = BTreeMap::new();
    for (addr, port, dom) in rows {
        let root_idx = doms.binary_search(&dom).unwrap_or(0);
        out.entry(addr).or_insert((port, root_idx));
    }
    out
}

/// PCI domain prefix for an RDMA device under `root`.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn pci_domain(root: &Path, device: &str) -> String {
    let link = root.join(device).join("device");
    let target = fs::canonicalize(&link)
        .or_else(|_| fs::read_link(&link))
        .unwrap_or(link);
    let Some(name) = target.file_name().and_then(|n| n.to_str()) else {
        return String::new();
    };
    if name.bytes().filter(|&b| b == b':').count() == 2 {
        name.split_once(':')
            .map_or(String::new(), |(dom, _)| dom.to_string())
    } else {
        String::new()
    }
}

/// Unidirectional aggregate bytes/s of `fabric` from sysfs.
pub(crate) fn fabric_rate(fabric: &Fabric) -> Option<f64> {
    fabric_rate_in(Path::new(SYSFS), fabric)
}

/// Unidirectional aggregate bytes/s of `fabric` under `root`.
pub(crate) fn fabric_rate_in(root: &Path, fabric: &Fabric) -> Option<f64> {
    let sum = |ports: &[Port]| -> Option<f64> {
        if ports.is_empty() {
            return None;
        }
        let mut total = 0.0;
        for p in ports {
            let path = root.join(&p.device).join("ports/1/rate");
            let text = fs::read_to_string(path).ok()?;
            total += parse_rate(&text)?;
        }
        Some(total)
    };
    match fabric {
        Fabric::Mesh(ports) => sum(ports),
        Fabric::Ring { prev, next } => Some(sum(prev)?.min(sum(next)?)),
    }
}

/// Parses an infiniband `ports/1/rate` value into bytes/s.
pub(crate) fn parse_rate(text: &str) -> Option<f64> {
    let mut words = text.split_whitespace();
    let value: f64 = words.next()?.parse().ok()?;
    let unit = words.next()?;
    if !value.is_finite() || value <= 0.0 {
        return None;
    }
    let scale = match unit {
        "Tb/sec" | "Tb/s" => 1e12 / 8.0,
        "Gb/sec" | "Gb/s" => 1e9 / 8.0,
        "Mb/sec" | "Mb/s" => 1e6 / 8.0,
        _ => return None,
    };
    Some(value * scale)
}

/// Each port as `device:gid address`, with any traffic class.
pub fn describe(fabric: &Fabric) -> String {
    let mut out = Vec::new();
    for p in fabric.ports() {
        let path = Path::new(SYSFS).join(&p.device).join("ports/1/gids");
        let addr = fs::read_to_string(path.join(p.gid.to_string())).ok();
        let class = match p.tclass {
            0 => String::new(),
            class => format!(" tclass {class}"),
        };
        match addr.as_deref().and_then(ipv4) {
            Some(addr) => out.push(format!("{}:{} {addr}{class}", p.device, p.gid)),
            None => out.push(format!("{}:{}{class}", p.device, p.gid)),
        }
    }
    out.join(", ")
}

/// The first GID. Lists the others, if any.
fn pick(device: &str, found: &[(u32, Ipv4Addr)]) -> Result<u32, Error> {
    let Some(&(first, _)) = found.first() else {
        return Err(Error::Fit(format!("{device} lacks a RoCE v2 IPv4 GID")));
    };
    if found.len() > 1 {
        let all: Vec<String> = found.iter().map(|(i, a)| format!("{i} ({a})")).collect();
        eprintln!(
            "{device}: RoCE v2 IPv4 GIDs {}. Using {first}. Pick with {device}:GID",
            all.join(", ")
        );
    }
    Ok(first)
}

/// An IPv4 address from a GID in sysfs form.
fn ipv4(gid: &str) -> Option<Ipv4Addr> {
    let low = gid.trim().strip_prefix("0000:0000:0000:0000:0000:ffff:")?;
    let (hi, lo) = low.split_once(':')?;
    let word = u32::from_str_radix(hi, 16).ok()? << 16 | u32::from_str_radix(lo, 16).ok()?;
    Some(Ipv4Addr::from(word))
}

/// The device's RoCE v2 IPv4 GIDs under `root`, by index.
pub(crate) fn gids(root: &Path, device: &str) -> Result<Vec<(u32, Ipv4Addr)>, Error> {
    let base = root.join(device);
    let names = |dir: PathBuf| -> Result<Vec<String>, Error> {
        let mut out = Vec::new();
        for entry in fs::read_dir(dir)? {
            out.push(entry?.file_name().to_string_lossy().into_owned());
        }
        Ok(out)
    };
    let netdevs = names(base.join("device/net"))?;
    let port = base.join("ports/1");
    let mut indexes: Vec<u32> = Vec::new();
    for name in names(port.join("gids"))? {
        indexes.extend(name.parse::<u32>().ok());
    }
    indexes.sort_unstable();
    let text = |path: PathBuf| fs::read_to_string(path).unwrap_or_default();
    let mut found = Vec::new();
    for i in indexes {
        let kind = text(port.join(format!("gid_attrs/types/{i}")));
        let ndev = text(port.join(format!("gid_attrs/ndevs/{i}")));
        let Some(addr) = ipv4(&text(port.join(format!("gids/{i}")))) else {
            continue;
        };
        if kind.trim() == "RoCE v2" && netdevs.contains(&ndev.trim().to_string()) {
            found.push((i, addr));
        }
    }
    Ok(found)
}
