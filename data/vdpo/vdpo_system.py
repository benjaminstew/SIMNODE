"""
The unforced Van der Pol oscillator (VDPO) and its variant with time-triggered state jumps (type A of the
Obsidian note 'Discontinuities of interest'):

    base:  u' = v,   v' = mu (1 - u^2) v - u
    A:     base, plus a jump v+ = v- + a_k at known times tau_k                  (time-triggered state jump)

Each method of VDPO returns one of these as an ODESystem, a hybrid ODE with a discrete mode q (the number
of events so far, starting at 0):
    flow(t, y, q)   the right-hand side in mode q
    guard(q)        (g(t, y), direction): the next event fires when g crosses zero in that direction
                    (None = no more events)
    reset(y, q)     the new (y, q) just after the event
VDPO.simulate integrates any of them, restarting the solver at every event.
"""
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np
from scipy.integrate import solve_ivp

@dataclass
class ODESystem:
    flow: Callable                    # flow(t, y, q) -> dy/dt
    guard: Optional[Callable] = None  # guard(q) -> (g(t, y), direction), or None
    reset: Optional[Callable] = None  # reset(y, q) -> (y, q)


def vdp(y, mu):
    """Unforced VDPO right-hand side."""
    u, v = y
    return np.array([v, mu * (1 - u**2) * v - u])


def time_guard(times):
    """Guard for time-triggered events: in mode q (q events so far), the next event fires at t = times[q]."""
    return lambda q: (lambda t, y: t - times[q], +1) if q < len(times) else None


class VDPO:
    def __init__(self, mu=1.0, rtol=1e-10, atol=1e-10):
        self.mu = mu                       # damping strength
        self.rtol, self.atol = rtol, atol  # solver tolerances for simulate()

    def base(self):
        """Unforced, continuous VDPO: no events."""
        return ODESystem(flow=lambda t, y, q: vdp(y, self.mu))

    def time_triggered_state_jump(self, kick_times, kick_amounts):
        """A: v jumps by kick_amounts[k] at kick_times[k]; u is continuous.
        Kick times must be increasing and inside the simulated time window. q counts the kicks so far."""
        tau, a = np.asarray(kick_times, float), np.asarray(kick_amounts, float)
        return ODESystem(
            flow=lambda t, y, q: vdp(y, self.mu),
            guard=time_guard(tau),
            reset=lambda y, q: (y + [0.0, a[q]], q + 1),
        )

    def simulate(self, system, y0, t_eval):
        """Integrate an ODESystem from y0 over [t_eval[0], t_eval[-1]], restarting the solver at every event.

        Returns the states at t_eval, shape (len(t_eval), 2), and the event times. A state at exactly an
        event time is the pre-event value."""
        t_eval = np.asarray(t_eval, float)
        Y = np.full((len(t_eval), 2), np.nan)
        t, y, q = t_eval[0], np.asarray(y0, float), 0
        event_times = []
        while True:
            guard = system.guard(q) if system.guard else None
            events = None
            if guard is not None:
                g, direction = guard
                g.terminal, g.direction = True, direction
                events = [g]
            sol = solve_ivp(lambda tt, yy: system.flow(tt, yy, q), (t, t_eval[-1]), y, method="DOP853",
                            events=events, dense_output=True, rtol=self.rtol, atol=self.atol)
            if sol.status == -1:
                raise RuntimeError(sol.message)
            todo = np.isnan(Y[:, 0]) & (t_eval <= sol.t[-1])  # filled in order, so event times keep the pre-event value
            if todo.any():  # a short phase between two events may contain no observation
                Y[todo] = sol.sol(t_eval[todo]).T
            if sol.status == 0:  # reached the end of t_eval
                return Y, np.array(event_times)
            t = sol.t_events[0][0]
            y, q = system.reset(sol.y_events[0][0], q)
            event_times.append(t)
