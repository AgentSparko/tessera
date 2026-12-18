//! Change notices for the folders of kernel files.

use notify::Notify;
use std::io;
use std::path::Path;

/// Tells whether watched folders changed since the last look.
pub(crate) enum Watch {
    /// Opens on the next look, once the root exists.
    Closed,
    /// Notices for the root and its header folders.
    Open(Notify),
    /// This host has no notices. Each look sees a change.
    Polled,
}

impl Watch {
    /// Whether files under `root` may have changed since last look.
    pub(crate) fn look(&mut self, root: &Path) -> bool {
        match self {
            Self::Closed => match Notify::open(root) {
                Ok(notify) => *self = Self::Open(notify),
                Err(e) if e.kind() == io::ErrorKind::NotFound => {}
                Err(e) => {
                    if e.kind() != io::ErrorKind::Unsupported {
                        eprintln!("tessera: {}: scanning each launch ({e})", root.display());
                    }
                    *self = Self::Polled;
                }
            },
            Self::Open(notify) => match notify.drain() {
                Some(false) => return false,
                Some(true) => {}
                None => *self = Self::Closed,
            },
            Self::Polled => {}
        }
        true
    }

    /// Watches each folder between `root` and `path`.
    pub(crate) fn follow(&self, root: &Path, path: &Path) {
        let Self::Open(notify) = self else {
            return;
        };
        for dir in path.ancestors().skip(1) {
            if dir == root || !dir.starts_with(root) {
                return;
            }
            // Its parent sees a missing folder appear.
            let _ = notify.add(dir);
        }
    }
}

#[cfg(target_os = "linux")]
mod notify {
    use std::ffi::CString;
    use std::io;
    use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
    use std::os::unix::ffi::OsStrExt;
    use std::path::Path;

    /// Changes that can alter a kernel file or header.
    const MASK: u32 = libc::IN_MODIFY
        | libc::IN_ATTRIB
        | libc::IN_CLOSE_WRITE
        | libc::IN_MOVED_FROM
        | libc::IN_MOVED_TO
        | libc::IN_CREATE
        | libc::IN_DELETE
        | libc::IN_DELETE_SELF
        | libc::IN_MOVE_SELF
        | libc::IN_ONLYDIR;
    const HEAD: usize = size_of::<libc::inotify_event>();
    /// Room for one event with the longest name.
    const EVENT: usize = HEAD + libc::NAME_MAX as usize + 1;

    /// One inotify instance.
    pub(crate) struct Notify(OwnedFd);

    impl Notify {
        pub(crate) fn open(root: &Path) -> io::Result<Self> {
            // SAFETY: the arguments are plain flags. The result is checked.
            let fd = unsafe { libc::inotify_init1(libc::IN_NONBLOCK | libc::IN_CLOEXEC) };
            if fd < 0 {
                return Err(io::Error::last_os_error());
            }
            // SAFETY: `fd` is a new descriptor that `Self` alone owns.
            let notify = Self(unsafe { OwnedFd::from_raw_fd(fd) });
            notify.add(root)?;
            Ok(notify)
        }

        pub(crate) fn add(&self, dir: &Path) -> io::Result<()> {
            let path = CString::new(dir.as_os_str().as_bytes())?;
            // SAFETY: `path` is NUL-terminated and outlives the call.
            let wd = unsafe { libc::inotify_add_watch(self.0.as_raw_fd(), path.as_ptr(), MASK) };
            match wd < 0 {
                true => Err(io::Error::last_os_error()),
                false => Ok(()),
            }
        }

        /// Whether a change came. `None` when a watch is gone.
        pub(crate) fn drain(&self) -> Option<bool> {
            let mut seen = false;
            let mut buf = [0u8; EVENT];
            loop {
                // SAFETY: `buf` has `EVENT` writable bytes.
                let got = unsafe { libc::read(self.0.as_raw_fd(), buf.as_mut_ptr().cast(), EVENT) };
                if got == 0 {
                    return Some(seen);
                }
                if got < 0 {
                    match io::Error::last_os_error().kind() {
                        io::ErrorKind::WouldBlock => return Some(seen),
                        io::ErrorKind::Interrupted => continue,
                        _ => return None,
                    }
                }
                let mut at = 0;
                while at + HEAD <= got as usize {
                    // SAFETY: the kernel wrote whole events into `buf`.
                    let event = unsafe {
                        buf.as_ptr()
                            .add(at)
                            .cast::<libc::inotify_event>()
                            .read_unaligned()
                    };
                    if event.mask & libc::IN_IGNORED != 0 {
                        return None;
                    }
                    seen = true;
                    at += HEAD + event.len as usize;
                }
            }
        }
    }
}

#[cfg(not(target_os = "linux"))]
mod notify {
    use std::io;
    use std::path::Path;

    /// No notices on this host.
    pub(crate) struct Notify;

    impl Notify {
        pub(crate) fn open(_: &Path) -> io::Result<Self> {
            Err(io::ErrorKind::Unsupported.into())
        }

        pub(crate) fn add(&self, _: &Path) -> io::Result<()> {
            Ok(())
        }

        pub(crate) fn drain(&self) -> Option<bool> {
            Some(true)
        }
    }
}
