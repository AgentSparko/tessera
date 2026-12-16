//! A model on its own thread. Its runner cannot move.

use crate::Error;
use crate::api::Tokens;
use std::sync::{Mutex, mpsc};
use tessera_engine::metrics::{QueuedGuard, enter_request};
use tessera_tokenize::hf::Hf;

type Work<T> = Box<dyn FnOnce(&mut T) + Send>;

/// `f`, run in this thread's check and sizing scopes.
pub(crate) fn scoped<R>(f: impl FnOnce() -> R + Send) -> impl FnOnce() -> R + Send {
    let scopes = tessera_engine::sizer::Scopes::current();
    move || scopes.run(f)
}

/// Runs calls on `T` one at a time.
pub struct Worker<T> {
    work: Mutex<mpsc::Sender<Work<T>>>,
}

impl<T: 'static> Worker<T> {
    /// Calls `open` on a new thread, and waits for it.
    pub fn spawn(open: impl FnOnce() -> Result<T, Error> + Send + 'static) -> Result<Self, Error> {
        let (work, queue) = mpsc::channel::<Work<T>>();
        let (ready, opened) = mpsc::channel();
        let open = scoped(open);
        std::thread::spawn(move || match open() {
            Ok(mut model) => {
                let _ = ready.send(Ok(()));
                queue.iter().for_each(|w| w(&mut model));
            }
            Err(e) => drop(ready.send(Err(e))),
        });
        opened.recv().map_err(|_| "the model thread stopped")??;
        Ok(Self {
            work: Mutex::new(work),
        })
    }

    /// Runs `f` on the thread and waits for it.
    pub fn run<R: Send + 'static>(
        &self,
        f: impl FnOnce(&mut T) -> R + Send + 'static,
    ) -> Result<R, Error> {
        let (answer, answered) = mpsc::channel();
        let scope = tessera_engine::check::current_scope();
        let work = self.work.lock().map_err(|_| "the model stopped")?;
        let queued = QueuedGuard::enter();
        work.send(Box::new(move |m| {
            drop(queued);
            let _running = enter_request(0, true);
            let out = match scope {
                Some(scope) => scope.run(|| f(m)),
                None => f(m),
            };
            drop(_running);
            drop(answer.send(out));
        }))
        .map_err(|_| "the model stopped")?;
        drop(work);
        Ok(answered.recv().map_err(|_| "the model stopped")?)
    }
}

/// A model that holds its own tokenizer.
pub(crate) trait Words: 'static {
    fn words(&self) -> &Hf;
}

impl<T: Words> Tokens for Worker<T> {
    fn encode(&self, text: &str) -> Result<Vec<u32>, Error> {
        let text = text.to_string();
        self.run(move |p| p.words().encode_special(&text))?
    }

    fn decode(&self, ids: &[u32]) -> String {
        let ids = ids.to_vec();
        self.run(move |p| p.words().decode(&ids))
            .unwrap_or_default()
    }
}
