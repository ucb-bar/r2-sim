//! The port observer: the inputs at the ports of each Neutrino core, in
//! the order the simulator processes them, and the core's outputs. It
//! exists to drive an RTL model of one core (the port trace, crate
//! port-trace); the performance tracer is [`crate::tracer`]. With no
//! observer installed ([`crate::Sim::set_port_observer`]), each hook is
//! one branch.
//!
//! A task is named by its gid once it enters its owner's tables. Before
//! that (a local invoke that stalls, a forwarded invoke on its way, the
//! refused head of an inbound invoke table) it is named by its call: the
//! invoking core and the number of the invoke among that core's calls
//! ([`crate::tracer::TaskCall::n`]). [`PortEvent::Enter`] binds the two.

use nu_model::{AwaitAck, AwaitMsg, Dep, NeutrinoId, RequestId};

use crate::profile::Descriptor;
use crate::stats::Stall;
use crate::time::Cycle;

/// The call of a task: the invoking core and its call number.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Call {
    pub src: NeutrinoId,
    pub n: u64,
}

/// One port event of a core.
pub enum PortEvent<'a> {
    // Requests of the core's program, at their first attempt.
    /// `nu.invoke` (and a spawn): its descriptor and call.
    Invoke { desc: &'a Descriptor, call: Call },
    /// `nu.wait` on a key.
    Wait(Dep),
    /// `nu.wait` on the key 0.
    Fence,
    /// `nu.version`.
    Version { addr: u64, version: u64 },
    /// `nu.vreset` of the range at `addr` (any owner).
    VReset { addr: u64 },
    /// `nu.vreset_all`.
    VResetAll,
    /// `csrw epoch`.
    Epoch(u64),
    /// The program ended.
    Return,

    // Messages that arrive.
    /// An `Invoke` entered the inbound invoke table.
    MsgInvoke {
        from: NeutrinoId,
        desc: &'a Descriptor,
        call: Call,
    },
    /// A `VersionReset` entered the inbound invoke table.
    MsgVReset { from: NeutrinoId, addr: u64 },
    /// An `Await` arrived at the owner.
    MsgAwait(&'a AwaitMsg),
    /// An `AwaitAck` arrived for request `req` of this core.
    MsgAck { req: RequestId, ack: AwaitAck },
    /// A `Resolve` arrived for request `req` of this core.
    MsgResolve { req: RequestId },
    /// A `Start` from the parent.
    MsgStart {
        from: NeutrinoId,
        epoch: u64,
        spawn_gid: u64,
    },
    /// The `Return` of a child for this core's spawn task.
    MsgReturn { spawn_gid: u64 },

    // Other inputs.
    /// A PE took the ready task.
    Issue { gid: u64 },
    /// The completion port reported the end of the task (not a spawn).
    Complete { gid: u64 },
    /// The retry timer of request `req` ended: the `Await` goes again.
    Retry { req: RequestId },

    // Outputs.
    /// A task entered the scoreboard; its version (`None`: unversioned).
    Enter {
        gid: u64,
        call: Call,
        version: Option<u64>,
    },
    /// A program request stalled (at its first attempt).
    Stall(Stall),
    /// The head of the inbound invoke table waits for `table`.
    Refuse { call: Call, table: &'static str },
    /// The task's dependencies are resolved.
    Ready { gid: u64 },
    /// The task left the tables.
    Retire { gid: u64 },
    /// A program wait or fence ended.
    WaitDone,
    /// An `Await` left the core, for the task `gid` (`None`: a program
    /// wait).
    AwaitOut { msg: &'a AwaitMsg, gid: Option<u64> },
    /// An `AwaitAck` left the core.
    AckOut {
        to: NeutrinoId,
        req: RequestId,
        ack: AwaitAck,
    },
    /// A `Resolve` left the core.
    ResolveOut { to: NeutrinoId, req: RequestId },
    /// A forwarded `Invoke` left the outbound invoke table.
    InvokeOut { to: NeutrinoId, call: Call },
    /// A `VersionReset` left the outbound invoke table.
    VResetOut { to: NeutrinoId, addr: u64 },
    /// A `Start` left the core.
    StartOut {
        to: NeutrinoId,
        spawn_gid: u64,
        epoch: u64,
    },
    /// A `Return` left the core.
    ReturnOut { to: NeutrinoId, spawn_gid: u64 },
}

/// Receives the port events of every core.
pub trait PortObserver {
    /// Event `e` of core `nu` at cycle `now`.
    fn event(&mut self, now: Cycle, nu: NeutrinoId, e: PortEvent<'_>);
    /// The run ended.
    fn finish(&mut self) {}
}
