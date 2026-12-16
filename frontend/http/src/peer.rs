//! Client socket disconnect probing for HTTP requests.

use std::net::TcpStream;
use std::time::Duration;
use tessera_engine::Cancel;

/// Interval between socket disconnect probes during silent waits.
pub(crate) const DISCONNECT_POLL: Duration = Duration::from_millis(50);

/// Checks whether the remote peer closed `stream` without consuming bytes.
#[cfg(unix)]
pub(crate) fn peer_closed(stream: &TcpStream) -> bool {
    use std::io::{self, ErrorKind};
    use std::os::fd::AsRawFd;
    let mut byte = 0u8;
    let n = unsafe {
        libc::recv(
            stream.as_raw_fd(),
            (&mut byte as *mut u8).cast(),
            1,
            libc::MSG_PEEK | libc::MSG_DONTWAIT,
        )
    };
    if n == 0 {
        return true;
    }
    if n > 0 {
        return false;
    }
    !matches!(
        io::Error::last_os_error().kind(),
        ErrorKind::WouldBlock | ErrorKind::Interrupted
    )
}

#[cfg(windows)]
pub(crate) fn peer_closed(stream: &TcpStream) -> bool {
    use std::os::windows::io::AsRawSocket;
    #[repr(C)]
    struct WsaPollFd(usize, i16, i16);
    #[link(name = "ws2_32")]
    unsafe extern "system" {
        fn WSAPoll(fds: *mut WsaPollFd, nfds: u32, timeout: i32) -> i32;
        fn recv(s: usize, buf: *mut u8, len: i32, flags: i32) -> i32;
    }
    const POLLRDNORM: i16 = 0x0100;
    const POLL_DEAD: i16 = 0x0001 | 0x0002 | 0x0004;
    const MSG_PEEK: i32 = 2;
    let mut fd = WsaPollFd(stream.as_raw_socket() as usize, POLLRDNORM, 0);
    let ready = unsafe { WSAPoll(&mut fd, 1, 0) };
    if ready <= 0 {
        return ready < 0;
    }
    if (fd.2 & POLLRDNORM) != 0 {
        let mut byte = 0u8;
        return unsafe { recv(fd.0, &mut byte, 1, MSG_PEEK) <= 0 };
    }
    (fd.2 & POLL_DEAD) != 0
}

#[cfg(not(any(unix, windows)))]
pub(crate) fn peer_closed(_stream: &TcpStream) -> bool {
    false
}

/// Tracks client disconnect for one HTTP request.
#[derive(Default)]
pub struct Peer {
    pub(crate) cancel: Cancel,
    pub(crate) stream: Option<TcpStream>,
}

impl Peer {
    /// Returns the shared cancellation flag for this request.
    pub fn cancel(&self) -> Cancel {
        self.cancel.clone()
    }

    /// Checks whether the client disconnected and marks `cancel`.
    pub fn disconnected(&self) -> bool {
        if self.cancel.is_set() {
            return true;
        }
        if self.stream.as_ref().is_some_and(peer_closed) {
            self.cancel.set();
            return true;
        }
        false
    }
}
