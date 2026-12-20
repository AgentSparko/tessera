use crate::Error;
use crate::rank_wire::decide_plan;
use tessera_engine_comm::Sockets;
use tessera_lower::Error as Le;
use tessera_run::Error as Re;
use tessera_testkit::tcp_pair;

type P = Result<usize, Error>;
fn vote(r0: (P, P), r1: (P, P)) -> (Result<bool, Error>, Result<bool, Error>) {
    let (a, b) = tcp_pair().unwrap();
    let mut c0 = Sockets::over(0, vec![None, Some(a)]).unwrap();
    let mut c1 = Sockets::over(1, vec![Some(b), None]).unwrap();
    let t = std::thread::spawn(move || decide_plan(Some(&mut c1), r1.0, r1.1));
    (decide_plan(Some(&mut c0), r0.0, r0.1), t.join().unwrap())
}

#[test]
fn ranked_plan_votes() {
    let u = || Err(Error::Lower(Le::Unbound));
    let is_u = |r: Result<bool, Error>| matches!(r, Err(Error::Lower(Le::Unbound)));
    let is_d = |r: Result<bool, Error>| matches!(r, Err(Error::Run(Re::OutputsDisagree)));
    for (r0, r1, w) in [
        ((Ok(10), Ok(15)), (Ok(10), u()), false),
        ((Ok(10), Ok(15)), (u(), Ok(15)), true),
        ((Ok(20), Ok(15)), (Ok(10), u()), false),
        ((Ok(10), Ok(15)), (Ok(20), Ok(15)), true),
    ] {
        let (a, b) = vote(r0, r1);
        assert_eq!((a.unwrap(), b.unwrap()), (w, w));
    }
    let (a, b) = vote((Ok(10), u()), (u(), Ok(15)));
    assert!(is_u(a) && is_u(b));
    let (a, b) = vote((Ok(10), Ok(15)), (u(), u()));
    assert!(is_d(a) && is_u(b));
}
